"""A language model moves the gripper by naming Cartesian goals.

Each turn sends the instruction, every camera image and the gripper's state, named exactly as the
`move_gripper` tool takes it (metres, degrees from a straight-down grasp, gripper 0 closed to 1 open),
plus how far the last move landed from its target. The model answers with one tool call:

- `move_gripper(targets, note)`: name only the dimensions to change. The motion is interpolated at a
  fixed speed into an end-effector chunk, which the robot's controller follows.
- `give_up(reason, hindsight)`: end the episode as a failure. There is no "done" tool; the evaluator
  decides when the task is complete.

The manifest declares `model_access`, so MORAVEC_MODEL_BASE_URL, MORAVEC_MODEL and
MORAVEC_MODEL_API_KEY say where the model is. On a station they point at a relay on the container's own
loopback and the key is a placeholder. The robot's geometry is in deploy.yml.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
from typing import Any

import numpy as np
from moravec_policy.model_template import ModelTemplate
from openai import OpenAI
from PIL import Image

POSITION_AXES = ("x", "y", "z")
ANGLE_AXES = ("pitch_deg", "roll_deg", "yaw_deg")
AXES = (*POSITION_AXES, *ANGLE_AXES, "gripper")
DEFAULT_BOUNDS = {
    "pitch_deg": (-180.0, 180.0),
    "roll_deg": (-90.0, 90.0),
    "yaw_deg": (-180.0, 180.0),
    "gripper": (0.0, 1.0),
}
MAX_REPAIRS = 3
RELAY_LIMITS = {
    "model_call_cap_reached": "out of model calls: the episode's model calls are used up "
    "(max_model_calls_per_episode)",
    "model_time_limit_reached": "out of model time: the episode's model calls used all the "
    "time one episode may spend waiting for a model",
}
"""The relay's refusals that end an episode (the OpenAI-style error code), and what to say."""


class EpisodeEnded(RuntimeError):
    """End the attempt immediately, without issuing an action."""


class CapabilityFailure(RuntimeError):
    """The model exhausted its repairs or its provider refused the request."""


class InfrastructureFailure(RuntimeError):
    """The policy lost its connection to the model or received an unusable response."""


GIVE_UP_TOOL = {
    "type": "function",
    "function": {
        "name": "give_up",
        "description": "End the attempt if you cannot complete the task. State why and what you would try differently.",
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "hindsight": {"type": "string"}},
            "required": ["reason", "hindsight"],
            "additionalProperties": False,
        },
    },
}


def give_up(reason, hindsight=None):
    # Flushed stdout is captured in this episode's HDF5 trace under policy_logs/text.
    record = {"tool": "give_up", "reason": reason, "hindsight": hindsight}
    line = json.dumps(record)
    if len(line) <= 16_384:
        print(line, flush=True)
    else:
        # A station truncates a log line at 16 KiB. JSON can escape a single
        # Unicode character as twelve ASCII characters, so 1,000 always fit.
        for field in ("reason", "hindsight"):
            value = record[field]
            if value is None:
                continue
            for offset in range(0, max(1, len(value)), 1000):
                print(
                    json.dumps(
                        {
                            "tool": "give_up",
                            "field": field,
                            "offset": offset,
                            "text": value[offset : offset + 1000],
                        }
                    ),
                    flush=True,
                )
    raise EpisodeEnded(f"the model gave up: {_plain(reason)}")


def model_give_up(arguments):
    if not isinstance(arguments, dict) or any(
        not isinstance(arguments.get(key), str) for key in ("reason", "hindsight")
    ):
        raise ValueError("give_up requires reason and hindsight strings.")
    give_up(arguments["reason"], arguments["hindsight"])


def tool_arguments(raw):
    try:
        arguments = json.loads(raw)
    except (ValueError, TypeError, RecursionError) as error:
        # The JSON decoder also rejects excessive nesting and extremely long integers.
        raise ValueError("Invalid JSON tool arguments.") from error
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a JSON object.")
    return arguments


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # a JSON integer can exceed the floating-point range
        return False


def _plain(text: Any, limit: int = 300) -> str:
    """Model-written text as one printable line, for a failure detail."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())[:limit]


# --------------------------------------------------------------------------- #
# Orientation: three angles in degrees applied to a straight-down reference.
# --------------------------------------------------------------------------- #


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qnorm(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def _qmat(q):
    w, x, y, z = _qnorm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _axis_quat(axis: int, degrees: float):
    half = math.radians(degrees) / 2
    q = np.zeros(4)
    q[0], q[axis + 1] = math.cos(half), math.sin(half)
    return q


def _slerp(a, b, t):
    a, b = _qnorm(a), _qnorm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return _qnorm(a + t * (b - a))
    theta = math.acos(dot)
    return (math.sin((1 - t) * theta) * a + math.sin(t * theta) * b) / math.sin(theta)


def _angle_between_deg(a, b):
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(_qnorm(a), _qnorm(b)))))))


class Frame:
    """Converts reported poses to the named grasp-point values the model reads and writes."""

    def __init__(self, down_quat, grasp_offset_m):
        self.down = _qnorm(down_quat)
        self.offset = float(grasp_offset_m)

    def angles_to_quat(self, pitch, roll, yaw):
        # Extrinsic rotations about base x, then y, then z, applied to the reference.
        rotation = _qmul(_axis_quat(2, yaw), _qmul(_axis_quat(1, roll), _axis_quat(0, pitch)))
        return _qmul(rotation, self.down)

    def quat_to_angles(self, q):
        m = _qmat(_qmul(_qnorm(q), _qconj(self.down)))
        roll = math.asin(float(np.clip(-m[2, 0], -1, 1)))
        if abs(math.cos(roll)) > 1e-7:
            pitch, yaw = math.atan2(m[2, 1], m[2, 2]), math.atan2(m[1, 0], m[0, 0])
        else:  # gimbal lock: put the remaining rotation on pitch
            yaw, pitch = 0.0, math.atan2((1 if m[2, 0] < 0 else -1) * m[0, 1], m[1, 1])
        return math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0

    def tool_axis(self, q):
        """Direction the jaws point along; straight down at the reference orientation."""
        return _qmat(q) @ _qmat(self.down).T @ np.array([0.0, 0.0, -1.0])

    def pose_to_values(self, pose):
        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        grasp = pose[:3] + self.offset * self.tool_axis(pose[3:])
        pitch, roll, yaw = self.quat_to_angles(pose[3:])
        return {
            "x": grasp[0],
            "y": grasp[1],
            "z": grasp[2],
            "pitch_deg": pitch,
            "roll_deg": roll,
            "yaw_deg": yaw,
        }

    def values_to_pose(self, values):
        q = self.angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"])
        grasp = np.array([values["x"], values["y"], values["z"]])
        return np.concatenate([grasp - self.offset * self.tool_axis(q), q])


def jpeg_data_url(image) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(
        buffer, format="JPEG", quality=90
    )
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


class Conversation:
    """One environment's dialogue with the model (Chat Completions messages)."""

    def __init__(self, system: str):
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self.pending: list[dict[str, Any]] = []  # tool results owed before the next user turn
        self.last_target: np.ndarray | None = None
        self.calls = 0
        self.pending_opening: float | None = None
        self.opening: float | None = None
        self.opening_withheld = False
        self.ended: str | None = None
        self.step = 0

    def add_user(self, content: list[dict[str, Any]], keep_images: int) -> None:
        # Older camera frames are replaced by a note so the context stays bounded.
        image_turns = [
            m
            for m in self.messages
            if m["role"] == "user"
            and isinstance(m["content"], list)
            and any(part.get("type") == "image_url" for part in m["content"])
        ]
        for message in image_turns[: max(0, len(image_turns) - keep_images + 1)]:
            message["content"] = [
                part
                if part.get("type") != "image_url"
                else {"type": "text", "text": "[earlier image omitted]"}
                for part in message["content"]
            ]
        self.messages.extend(self.pending)
        self.pending = []
        self.messages.append({"role": "user", "content": content})


class ChatPolicy(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any], client: Any | None = None):
        super().__init__()
        if model_cfg.get("action_type", "ee") != "ee":
            raise ValueError("The LLM policy emits end-effector actions; set action_type: ee")
        self.model_name = os.environ.get("MORAVEC_MODEL", "")
        self.max_llm_calls = int(os.environ.get("MORAVEC_MODEL_MAX_CALLS_PER_EPISODE", 100))
        # No retries: a station's relay retries what may be retried, and counts every request.
        self.client = client or OpenAI(
            base_url=os.environ["MORAVEC_MODEL_BASE_URL"],
            api_key=os.environ["MORAVEC_MODEL_API_KEY"],
            max_retries=0,
        )

    def chat(self, messages, tools):
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=tools,
                tool_choice="auto",  # Claude models refuse "required"; a reply without a call is asked again
                parallel_tool_calls=False,
                max_completion_tokens=16_384,
            )
        except Exception as error:
            # The relay refuses a call past the episode's limits with an OpenAI-style error.
            # The station independently classifies relay infrastructure failures.
            body = getattr(error, "body", None)
            code = getattr(error, "code", None) or (
                body.get("code") if isinstance(body, dict) else None
            )
            if code in RELAY_LIMITS:
                give_up(RELAY_LIMITS[code])
            status = getattr(error, "status_code", None)
            if code in {"model_request_refused", "response_too_large"} or (
                status is not None and 400 <= status < 500 and status not in (401, 403, 408, 429)
            ):
                raise CapabilityFailure(f"model request refused: {code or status}") from error
            raise InfrastructureFailure(
                f"model service error: {code or type(error).__name__}"
            ) from error
        return response


def completion_message(response):
    choices = getattr(response, "choices", None)
    if choices and getattr(choices[0], "finish_reason", None) == "length":
        raise EpisodeEnded("model_output_truncated: the completion reached its output token limit")
    if not choices or getattr(choices[0], "message", None) is None:
        raise InfrastructureFailure("model service returned an empty completion")
    return choices[0].message


def wrist_clearance(state, prefix=""):
    limits = state.get(prefix + "arm_joint_position_limits")
    if limits is None:
        return "Wrist joint travel unavailable."
    lower, upper = limits[-1]
    position = state[prefix + "arm_joint_state"][-1]
    decreasing, increasing = np.degrees([position - lower, upper - position])
    return f"Wrist joint travel (deg): decreasing={decreasing:.1f}, increasing={increasing:.1f}."


class Model(ChatPolicy):
    def __init__(self, model_cfg: dict[str, Any], client: Any | None = None):
        super().__init__(model_cfg, client)
        self.keep_images = max(1, int(model_cfg.get("keep_image_turns", 1)))
        self.embodiment_notes = str(model_cfg.get("embodiment_notes") or "").strip()
        self.frame = Frame(
            model_cfg.get("down_quat_wxyz", [0, 1, 0, 0]), model_cfg.get("grasp_offset_m", 0.0)
        )
        self.control_hz = float(model_cfg.get("control_hz", 15))
        self.max_step_m = float(model_cfg.get("max_step_m", 0.02))
        self.max_step_deg = float(model_cfg.get("max_step_deg", 6.0))
        self.max_duration_s = float(model_cfg.get("max_duration_s", 10.0))
        self.gripper_dwell_steps = max(1, int(model_cfg.get("gripper_dwell_steps", 8)))
        self.bounds = dict(DEFAULT_BOUNDS)
        self.bounds.update(
            {name: tuple(bound) for name, bound in (model_cfg.get("bounds") or {}).items()}
        )
        self.tools = self._tools()
        self.reset()

    # ------------------------------------------------------------------ protocol

    def reset(self):
        self._obs: dict[int, dict] = {}
        self._order: list[int] = [0]
        self._conversations: dict[int, Conversation] = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._order = [obs.get("env_idx", index) for index, obs in enumerate(obs_list)]
        self._obs = dict(zip(self._order, obs_list, strict=True))

    def get_action(self):
        return self.get_action_batch([self._order[0]])[0]

    def get_action_batch(self, env_idx_list=None):
        indices = self._order if env_idx_list is None else env_idx_list
        if len(indices) > 1:
            raise ValueError(
                "A terminal result ends one episode. Request one environment per action call."
            )
        missing = [index for index in indices if index not in self._obs]
        if missing:
            raise ValueError(f"No observation for env_idx {missing}; call update_obs first")
        return [self._act(index) for index in indices]

    # ------------------------------------------------------------------ prompt

    def _system_message(self) -> str:
        text = (
            "You are controlling a robot arm with a parallel-jaw gripper. You receive RGB camera images, "
            "the gripper's current grasp-point state in the same dimensions move_gripper takes, and a task "
            "instruction. Move with move_gripper by naming only the dimensions you want to change. Targets "
            "must be estimated from the images; no depth or coordinate query is available. Respond with "
            "exactly one tool call per turn. After each motion the next observation reports how far the "
            "grasp point ended up from what you asked for, so check it before assuming a motion landed. "
            f"You have at most {self.max_llm_calls} turns, and the episode also has its own time limit; a "
            "motion takes time in proportion to how far it travels, so small corrections are cheap."
        )
        if self.embodiment_notes:
            text += f"\n\nEmbodiment notes:\n{self.embodiment_notes}"
        return text

    def _tools(self) -> list[dict[str, Any]]:
        bounds = ", ".join(
            f"{name}: [{low:.4g}, {high:.4g}]" for name, (low, high) in self.bounds.items()
        )
        move = {
            "type": "function",
            "function": {
                "name": "move_gripper",
                "description": (
                    "Move to absolute grasp-point targets in the robot base frame. Name only the dimensions "
                    "you intend to change; every unnamed dimension holds its observed value. Positions are "
                    "metres. Orientation is three angles in degrees measured from a straight-down grasp: at "
                    "pitch_deg = roll_deg = yaw_deg = 0 the jaws point down. pitch_deg turns about base +x, "
                    "roll_deg about base +y, and yaw_deg about base +z, which rotates the jaws of a "
                    "straight-down grasp. The motion plays at a fixed safe speed; a move needing over "
                    f"{self.max_duration_s:g} s is refused and has to be split. A gripper value (0 closed, "
                    "1 open) named alongside a pose moves the jaws only after the arm has arrived. "
                    f"Bounds: {bounds}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "targets": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                            "description": "Dimension name to value. Valid names: "
                            + ", ".join(AXES),
                        },
                        "note": {
                            "type": "string",
                            "description": "What you see now and why you chose this motion, briefly.",
                        },
                    },
                    "required": ["targets", "note"],
                },
            },
        }
        return [move, GIVE_UP_TOOL]

    def _miss(self, current, target):
        wanted = self.frame.pose_to_values(target)
        distance_mm = np.linalg.norm([current[k] - wanted[k] for k in POSITION_AXES]) * 1000
        return distance_mm, _angle_between_deg(current["pose"][3:], target[3:])

    def _observation_content(
        self, obs: dict, conversation: Conversation, current: dict
    ) -> list[dict]:
        lines = [
            f"Goal: {obs.get('instruction', '')}",
            "Grasp-point state, named as move_gripper takes it (metres; degrees from straight down):",
        ]
        for axis in AXES:
            value = current[axis]
            lines.append(
                f"{axis}={value:.1f}"
                if axis in ANGLE_AXES
                else f"{axis}={value:.2f}"
                if axis == "gripper"
                else f"{axis}={value:.4f}"
            )
        lines.append(wrist_clearance(obs["state"]))
        if conversation.last_target is not None:
            distance_mm, angle = self._miss(current, conversation.last_target)
            lines.append(
                f"The previous move landed {distance_mm:.1f} mm and {angle:.1f} deg from its target."
            )
            if conversation.opening_withheld:
                lines.append("The jaw change was withheld because the grasp point did not arrive.")
        conversation.opening_withheld = False
        content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
        for name, camera in obs.get("vision", {}).items():
            image = camera["color"] if isinstance(camera, dict) else camera
            content.append({"type": "text", "text": f"camera '{name}' (step {conversation.step}):"})
            content.append({"type": "image_url", "image_url": {"url": jpeg_data_url(image)}})
        return content

    # ------------------------------------------------------------------ turn

    def _state(self, obs: dict) -> dict[str, Any]:
        pose = np.asarray(obs["state"]["ee_pose"], dtype=np.float64).reshape(7)
        values = self.frame.pose_to_values(pose)
        values["gripper"] = float(np.asarray(obs["state"]["ee_joint_state"]).reshape(-1)[0])
        values["pose"] = pose
        return values

    def _complete(self, conversation: Conversation):
        response = self.chat(conversation.messages, self.tools)
        conversation.calls += 1
        message = completion_message(response)
        calls = list(message.tool_calls or [])
        private = any(c.function.name == "give_up" for c in calls)
        assistant = {"role": "assistant", "content": None if private else message.content}
        if not private:
            for field in ("reasoning_details", "phase"):
                value = getattr(message, field, None)
                if value is not None:
                    assistant[field] = value
        if calls:
            assistant["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.function.name,
                        "arguments": "{}" if private else c.function.arguments,
                    },
                }
                for c in calls
            ]
        if calls or message.content:
            conversation.messages.append(assistant)
        return calls

    def _act(self, env_idx: int) -> list[dict[str, np.ndarray]]:
        obs = self._obs[env_idx]
        conversation = self._conversations.setdefault(env_idx, Conversation(self._system_message()))
        if conversation.ended is not None:
            raise EpisodeEnded(conversation.ended)
        try:
            return self._choose_action(obs, conversation)
        except EpisodeEnded as end:
            conversation.ended = str(end)
            raise

    def _choose_action(self, obs, conversation):
        current = self._state(obs)
        if conversation.pending_opening is not None:
            opening = conversation.pending_opening
            conversation.pending_opening = None
            mm, degrees = self._miss(current, conversation.last_target)
            if mm <= 2 and degrees <= 2:
                conversation.opening = opening
                conversation.step += self.gripper_dwell_steps
                return [
                    {
                        "ee_pose": conversation.last_target.astype(np.float32),
                        "ee_joint_state": np.array([opening], np.float32),
                    }
                ] * self.gripper_dwell_steps
            conversation.opening_withheld = True
        if conversation.calls >= self.max_llm_calls:
            give_up(RELAY_LIMITS["model_call_cap_reached"])
        if conversation.opening is None:
            conversation.opening = float(
                obs["state"].get("ee_joint_target", [current["gripper"]])[0]
            )

        conversation.add_user(
            self._observation_content(obs, conversation, current), self.keep_images
        )
        repairs = 0
        while conversation.calls < self.max_llm_calls:
            calls = self._complete(conversation)
            if len(calls) != 1:
                repairs += 1
                if repairs >= MAX_REPAIRS:
                    raise CapabilityFailure(
                        "the model kept failing to produce exactly one tool call"
                    )
                conversation.messages += [
                    {"role": "tool", "tool_call_id": c.id, "content": "Ignored."} for c in calls
                ]
                conversation.messages.append(
                    {"role": "user", "content": "Reply with exactly one tool call."}
                )
                continue
            call = calls[0]
            try:
                arguments = tool_arguments(call.function.arguments)
                result = None
            except (ValueError, TypeError) as error:
                arguments, result = None, str(error)
            if call.function.name == "give_up" and result is None:
                try:
                    model_give_up(arguments)
                except ValueError as error:
                    result = str(error)
            elif isinstance(arguments, dict) and call.function.name == "move_gripper":
                chunk, result = self._move(arguments, current, conversation)
                if chunk is not None:
                    conversation.pending = [
                        {"role": "tool", "tool_call_id": call.id, "content": result}
                    ]
                    conversation.step += len(chunk)
                    return chunk
            elif arguments is not None:
                result = f"unknown tool {call.function.name!r}"
            repairs += 1
            if repairs >= MAX_REPAIRS:
                raise CapabilityFailure("the model kept failing to produce a valid tool call")
            conversation.messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": str(result)}
            )
        give_up(RELAY_LIMITS["model_call_cap_reached"])

    def _move(self, arguments: dict, current: dict, conversation: Conversation):
        """Return a motion or a repair message for the model."""
        targets = arguments.get("targets")
        if not isinstance(targets, dict) or not targets:
            return (
                None,
                "move_gripper.targets must be a non-empty object of named dimensions.",
            )
        goal = {axis: current[axis] for axis in AXES}
        notes = []
        for name, value in targets.items():
            if name not in AXES:
                return None, f"unknown dimension {name!r}; valid names are {', '.join(AXES)}."
            if not finite_number(value):
                return None, f"{name} must be a finite number."
            if name in self.bounds:
                low, high = self.bounds[name]
                clamped = min(max(float(value), low), high)
                if clamped != value:
                    notes.append(f"{name} clamped from {value:g} to {clamped:g}")
                value = clamped
            goal[name] = float(value)

        start = current["pose"]
        moves_arm = any(axis in targets for axis in (*POSITION_AXES, *ANGLE_AXES))
        end = self.frame.values_to_pose(goal) if moves_arm else start
        travel = math.dist(end[:3], start[:3]) / self.max_step_m
        turn = _angle_between_deg(start[3:], end[3:]) / self.max_step_deg
        if not math.isfinite(travel):
            return None, "Refused: split this move to fit the playout cap."
        steps = max(1, math.ceil(max(travel, turn) - 1e-6))
        opening = conversation.opening
        change_jaw = "gripper" in targets and abs(goal["gripper"] - opening) > 1e-3
        total = steps + (self.gripper_dwell_steps if change_jaw else 0)
        if total / self.control_hz > self.max_duration_s:
            return (
                None,
                (
                    f"Refused: this move needs {total / self.control_hz:.1f} s, over the "
                    f"{self.max_duration_s:g} s limit. Split it into shorter moves."
                ),
            )
        chunk = []
        for step in range(1, steps + 1):
            t = step / steps
            position = start[:3] + t * (end[:3] - start[:3])
            chunk.append(
                {
                    "ee_pose": np.concatenate([position, _slerp(start[3:], end[3:], t)]).astype(
                        np.float32
                    ),
                    "ee_joint_state": np.array([opening], dtype=np.float32),
                }
            )
        conversation.last_target = end
        conversation.pending_opening = goal["gripper"] if change_jaw else None
        result = f"Accepted; the motion takes {len(chunk)} control steps."
        if change_jaw:
            result += " The jaws will change after measured arrival."
        if notes:
            result += " " + "; ".join(notes) + "."
        return chunk, result
