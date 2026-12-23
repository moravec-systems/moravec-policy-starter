"""A hosted model picks the next step; the small model in this container does the moving.

The hosted model is any OpenAI-style chat endpoint, named by MORAVEC_MODEL_BASE_URL, MORAVEC_MODEL and
MORAVEC_MODEL_API_KEY. On a station that is a relay, so the container has no network and no key.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.request

import cv2
import numpy as np

from moravec_policy.policy.small_franka.model import CAMERAS, CHUNK
from moravec_policy.policy.small_franka.model import Model as SmallModel

STEPS = {"pick": "Pick up the red block.", "place": "Place the block on the green plate."}
ASK_EVERY = 2  # chunks, about one second of motion
PROMPT = """You direct a robot arm. Goal: {goal}
Answer with JSON only: {{"step": "pick"}}, {{"step": "place"}} or {{"step": "done"}}.
pick: grasp the block and lift it. place: put the held block on the plate and let go. done: stop moving.
Keep the current step until it has finished."""


def ask(messages: list[dict]) -> str:
    """One chat completion, with nothing but the standard library."""
    request = urllib.request.Request(
        os.environ["MORAVEC_MODEL_BASE_URL"] + "/chat/completions",
        json.dumps({"model": os.environ["MORAVEC_MODEL"], "messages": messages}).encode(),
        {"content-type": "application/json", "authorization": "Bearer " + os.environ["MORAVEC_MODEL_API_KEY"]})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return json.load(reply)["choices"][0]["message"]["content"]


def picture(image: np.ndarray) -> dict:
    data = base64.b64encode(cv2.imencode(".jpg", image[:, :, ::-1])[1]).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


class Model(SmallModel):
    def reset(self) -> None:
        super().reset()
        self.step, self.chunks, self.past = None, 0, []

    def get_action(self) -> list[dict]:
        if self.chunks % ASK_EVERY == 0:
            self.choose()
        self.chunks += 1
        if self.step == "done":
            joints = self.obs["state"]["arm_joint_state"]
            return [{"arm_joint_state": joints, "ee_joint_state": np.ones(1, np.float32)}] * CHUNK
        self.obs = {**self.obs, "instruction": STEPS[self.step]}
        return super().get_action()

    def choose(self) -> None:
        state = self.obs["state"]
        facts = {"gripper_opening": round(float(state["ee_joint_state"][0]), 2),
                 "flange_height_m": round(float(state["ee_pose"][2]), 3), "steps_so_far": self.past}
        views = [picture(self.obs["vision"][name]["color"]) for name in CAMERAS]
        answer = ask([{"role": "system", "content": PROMPT.format(goal=self.obs["instruction"])},
                      {"role": "user", "content": [{"type": "text", "text": json.dumps(facts)}, *views]}])
        found = re.search(r'"step"\s*:\s*"(\w+)"', answer or "")
        if not found or found[1] not in (*STEPS, "done"):
            raise ValueError(f"the hosted model answered {answer!r}")
        if found[1] != self.step:
            self.past.append(found[1])
            print("step:", found[1], facts, flush=True)
        self.step = found[1]
