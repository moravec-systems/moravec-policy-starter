"""Vision-language policy for the two YAM arms. All positions refer to the fingertip midpoint."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from moravec_policy.policy.llm_agent.model import (
    GIVE_UP_TOOL,
    MAX_REPAIRS,
    RELAY_LIMITS,
    CapabilityFailure,
    ChatPolicy,
    EpisodeEnded,
    Frame,
    _angle_between_deg,
    _plain,
    _qmat,
    _slerp,
    completion_message,
    finite_number,
    give_up,
    jpeg_data_url,
    model_give_up,
    tool_arguments,
    wrist_clearance,
)

ARMS = ("left", "right")
FRAME = Frame([1, 0, 0, 0], 0.0)  # YAM orientation reference; each mount supplies its TCP.
AXES = ("x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg")
SYSTEM = """Control two YAM arms through move_grippers. Each arm's fingertip midpoint is
reported in its own base frame in millimetres. Both bases face across the bench: +x forward,
+y left, +z up. Orientation is extrinsic XYZ Euler angles in degrees (zero points the jaws
down). Relative rotations add to the measured extrinsic XYZ Euler angles component by
component. Omitted axes keep their measured
values. An opening is always absolute (0 closed, 1 open). An omitted opening keeps its
command. An omitted arm holds its last commanded pose. The named arms move together and
their jaws change on arrival. Cross-check the labeled camera views before precise contact. The next turn reports measured
errors even for an unreachable or obstructed target. The station judges success. Use a
small move or hold to let an interaction settle; give_up ends the episode as a failure."""

ARM_COMMAND = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["absolute", "relative"]},
        **{name: {"type": "number"} for name in AXES},
        "opening": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["mode"],
    "additionalProperties": False,
}


def tool(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool(
        "move_grippers",
        "Command either or both grippers. Include a short observation for your next turn.",
        {"left": ARM_COMMAND, "right": ARM_COMMAND, "note": {"type": "string"}},
    ),
    GIVE_UP_TOOL,
]


@dataclass
class Grasp:
    xyz_mm: np.ndarray
    quat: np.ndarray
    opening: float
    tcp_offset: np.ndarray

    @classmethod
    def measured(cls, state, arm):
        flange = state[f"{arm}_ee_pose"]
        tcp_offset = state[f"{arm}_ee_tcp_offset"]
        xyz = flange[:3] + _qmat(flange[3:]) @ tcp_offset
        return cls(
            xyz * 1000, flange[3:].copy(), float(state[f"{arm}_ee_joint_state"][0]), tcp_offset
        )

    def angles(self):
        return np.array(FRAME.quat_to_angles(self.quat))

    def output(self, arm):
        flange = self.xyz_mm / 1000 - _qmat(self.quat) @ self.tcp_offset
        return {
            f"{arm}_ee_pose": np.r_[flange, self.quat].astype(np.float32),
            f"{arm}_ee_joint_state": np.array([self.opening], dtype=np.float32),
        }

    def goal(self, command, opening):
        if not isinstance(command, dict) or command.get("mode") not in ("absolute", "relative"):
            raise ValueError("Each named arm requires mode absolute or relative.")
        values = np.r_[self.xyz_mm, self.angles()]
        for name, value in command.items():
            if name == "mode":
                continue
            if not finite_number(value):
                raise ValueError(f"{name} must be a finite number.")
            if name == "opening" and 0 <= value <= 1:
                opening = value
            elif name in AXES:
                i = AXES.index(name)
                values[i] = value + (values[i] if command["mode"] == "relative" else 0)
            else:
                raise ValueError(f"Invalid axis or opening: {name}.")
        quat = (
            self.quat
            if not any(k in command for k in AXES[3:])
            else FRAME.angles_to_quat(*values[3:])
        )
        return replace(self, xyz_mm=values[:3], quat=quat, opening=opening)


def action_row(grasps):
    return {k: v for arm, grasp in grasps.items() for k, v in grasp.output(arm).items()}


class Model(ChatPolicy):
    def __init__(self, model_cfg, client=None):
        super().__init__(model_cfg, client)
        self.max_duration_s = float(model_cfg.get("max_duration_s", 10.0))
        self.reset()

    def reset(self):
        self.obs = None
        self.goals = {}
        self.moving_arms = set()
        self.history = deque(maxlen=4)
        self.calls = 0
        self.ended = None
        self.settle_ticks = 0
        self.openings = {}

    def update_obs(self, obs):
        self.obs = obs
        if not self.openings:
            state = obs["state"]
            self.openings = {
                arm: float(state.get(f"{arm}_ee_joint_target", state[f"{arm}_ee_joint_state"])[0])
                for arm in ARMS
            }

    def _motion(self, args, current):
        if (
            not isinstance(args, dict)
            or not any(a in args for a in ARMS)
            or set(args) - {*ARMS, "note"}
        ):
            raise ValueError("Specify left, right or both.")
        goals = {}
        starts = current.copy()
        steps = 1
        for arm, start in current.items():
            opening = self.openings[arm]
            if arm not in args:
                # A loaded arm can sag slightly below its target. Rebasing a hold on its
                # measurement at every turn lets that small error accumulate indefinitely.
                held = self.goals.get(arm, start)
                starts[arm] = goals[arm] = replace(held, opening=opening)
                continue
            goal = start.goal(args[arm], opening)
            goals[arm] = goal
            # At 25 Hz: up to 0.20 m/s and 100 deg/s, synchronized across both arms.
            distance = math.dist(goal.xyz_mm, start.xyz_mm)
            if not math.isfinite(distance):
                raise ValueError("Split this move to fit the playout cap.")
            angle = _angle_between_deg(start.quat, goal.quat)
            steps = max(steps, math.ceil(distance / 8), math.ceil(angle / 4))
        # Reserve jaw ticks, then spend any remaining time on measured arrival checks.
        jaw_ticks = 5 if any(goal.opening != self.openings[a] for a, goal in goals.items()) else 0
        spare = math.floor(25 * self.max_duration_s) - steps - jaw_ticks
        if spare < 0:
            raise ValueError(f"Split the move to fit the {self.max_duration_s:g} s playout cap.")
        chunk = []
        for i in range(1, steps + 1):
            t = i / steps
            targets = {
                arm: replace(
                    start,
                    xyz_mm=start.xyz_mm + t * (goals[arm].xyz_mm - start.xyz_mm),
                    quat=_slerp(start.quat, goals[arm].quat, t),
                    opening=self.openings[arm],
                )
                for arm, start in starts.items()
            }
            chunk.append(action_row(targets))
        self.goals = goals
        self.moving_arms = goals.keys() & args.keys()
        self.settle_ticks = min(12, spare)
        return chunk

    def get_action(self):
        if self.ended is not None:
            raise EpisodeEnded(self.ended)
        current = {arm: Grasp.measured(self.obs["state"], arm) for arm in ARMS}
        residuals = {}
        for arm, goal in self.goals.items():
            actual = current[arm]
            residuals[arm] = (
                goal.xyz_mm - actual.xyz_mm,
                _angle_between_deg(goal.quat, actual.quat),
            )
        continuation = self._continue_motion(residuals)
        if continuation:
            return continuation
        content = self._observation(current, residuals)
        try:
            return self._choose_move(current, content)
        except EpisodeEnded as end:
            self.ended = str(end)
            raise

    def _continue_motion(self, residuals):
        arrived = all(
            np.linalg.norm(residuals[arm][0]) <= 2 and residuals[arm][1] <= 2
            for arm in self.moving_arms
        )
        # The runner asks again when a chunk ends, not when the joints have settled. Reuse the
        # endpoint locally for at most 0.48 simulated seconds. Never spend a model call waiting.
        if not arrived and self.settle_ticks:
            ticks = min(3, self.settle_ticks)
            self.settle_ticks -= ticks
            holds = {
                arm: replace(goal, opening=self.openings[arm]) for arm, goal in self.goals.items()
            }
            return [action_row(holds)] * ticks
        if self.goals and arrived:
            changed = any(
                abs(goal.opening - self.openings[arm]) > 1e-4 for arm, goal in self.goals.items()
            )
            self.openings = {arm: goal.opening for arm, goal in self.goals.items()}
            if changed:
                return [action_row(self.goals)] * 5  # allow jaw motion before observing the grasp
        return None

    def _observation(self, current, residuals):
        lines = [self.obs["instruction"]]
        for arm, actual in current.items():
            numbers = np.r_[actual.xyz_mm, actual.angles()].round(2).tolist()
            lines.append(
                f"{arm} {dict(zip(AXES, numbers, strict=True))} opening={actual.opening:.3f}, commanded_opening={self.openings[arm]:.3f}"
            )
            lines.append(f"{arm} {wrist_clearance(self.obs['state'], arm + '_')}")
            if arm in residuals:
                delta, angle = residuals[arm]
                lines.append(
                    f"{arm} target minus measured xyz_mm={delta.round(2).tolist()}, "
                    f"distance={np.linalg.norm(delta):.2f} mm, rotation={angle:.2f} deg."
                )
                if abs(self.goals[arm].opening - self.openings[arm]) > 1e-4:
                    lines.append(f"{arm} opening change withheld because the pose was not reached.")
        lines.extend(self.history)
        content = [{"type": "text", "text": "\n".join(lines)}]
        for name, view in self.obs["vision"].items():
            frame = view["color"]
            content.extend(
                [
                    {"type": "text", "text": name},
                    {"type": "image_url", "image_url": {"url": jpeg_data_url(frame)}},
                ]
            )
        return content

    def _choose_move(self, current, content):
        for attempt in range(1, MAX_REPAIRS + 1):
            if self.calls >= self.max_llm_calls:
                give_up(RELAY_LIMITS["model_call_cap_reached"])
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": content},
            ]
            response = self.chat(messages, TOOLS)
            self.calls += 1
            calls = completion_message(response).tool_calls or []
            try:
                if len(calls) != 1:
                    raise ValueError("Choose exactly one tool.")
                fn = calls[0].function
                args = tool_arguments(fn.arguments)
                if fn.name == "give_up":
                    model_give_up(args)
                if fn.name != "move_grippers":
                    raise ValueError("Choose move_grippers or give_up.")
                motion = self._motion(args, current)
            except (ValueError, TypeError) as error:
                if attempt == MAX_REPAIRS:
                    raise CapabilityFailure(f"invalid model command: {error}") from error
                content.append({"type": "text", "text": f"Rejected command: {_plain(error)}"})
                continue
            self.history.append("Previous command: " + _plain(json.dumps(args), 400))
            return motion
