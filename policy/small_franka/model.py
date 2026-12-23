"""A small action-chunking policy for one Franka arm with a Robotiq 2F-85. Runs on a CPU.

In: two camera images, joint angles, end-effector pose, gripper opening and one of three
instructions. Out: the next 8 absolute joint targets with a gripper value each. It keeps no memory.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from moravec_policy.model_template import ModelTemplate

CAMERAS = ("wrist", "exterior_1")
INSTRUCTIONS = (
    "Put the red block on the green plate.",
    "Pick up the red block.",
    "Place the block on the green plate.",
)
CHUNK = 8
JOINTS = 7
STATE = 15  # 7 joints, ee position and quaternion, gripper opening
WEIGHTS = Path(__file__).with_name("weights.pt")


def instruction_id(text: str) -> int:
    """Which trained instruction this is, ignoring case and punctuation. Any other is an error."""
    words = [re.findall(r"[a-z]+", t.lower()) for t in (text, *INSTRUCTIONS)]
    if words[0] not in words[1:]:
        raise ValueError(f"this policy was trained on {INSTRUCTIONS}, not {text!r}")
    return words[1:].index(words[0])


def inputs(obs: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """One station observation as (images [camera, H, W, 3] uint8, state, instruction id)."""
    images = np.stack([obs["vision"][c]["color"] for c in CAMERAS])
    s = obs["state"]
    state = np.concatenate([s["arm_joint_state"], s["ee_pose"], s["ee_joint_state"]])
    return images, state.astype(np.float32), instruction_id(obs["instruction"])


class Eye(nn.Module):
    """A small CNN ending in spatial softmax: where in the picture each of 64 features is."""

    def __init__(self) -> None:
        super().__init__()
        layers, width = [], 3
        for out, kernel, stride in ((32, 5, 2), (64, 3, 2), (64, 3, 1), (64, 3, 1)):
            layers += [nn.Conv2d(width, out, kernel, stride, kernel // 2), nn.GroupNorm(8, out), nn.ReLU()]
            width = out
        self.net = nn.Sequential(*layers, nn.Conv2d(64, 64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.net(x)
        h, w = maps.shape[-2:]
        p = maps.flatten(2).softmax(-1).unflatten(2, (h, w))
        xs = torch.linspace(-1, 1, w, device=x.device)
        ys = torch.linspace(-1, 1, h, device=x.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


class Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.eyes = nn.ModuleList(Eye() for _ in CAMERAS)
        self.words = nn.Embedding(len(INSTRUCTIONS), 32)
        width = 128 * len(CAMERAS) + STATE + 32
        self.head = nn.Sequential(
            nn.Linear(width, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, CHUNK * (JOINTS + 1)))
        for name, size in (("mean", STATE), ("std", STATE), ("scale", JOINTS)):
            self.register_buffer(name, torch.ones(size))

    def forward(self, images: torch.Tensor, state: torch.Tensor, instruction: torch.Tensor):
        """images [B, camera, 3, H, W] in 0..1 -> joint offsets in units of `scale`, gripper logits."""
        seen = [eye(images[:, i] - 0.5) for i, eye in enumerate(self.eyes)]
        x = torch.cat([*seen, (state - self.mean) / self.std, self.words(instruction)], -1)
        out = self.head(x).unflatten(-1, (CHUNK, JOINTS + 1))
        return out[..., :JOINTS], out[..., JOINTS]


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict) -> None:
        self.net = Network().eval()
        self.net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.reset()

    def reset(self) -> None:
        self.obs = None

    def update_obs(self, obs: dict) -> None:
        self.obs = obs

    @torch.inference_mode()
    def get_action(self) -> list[dict]:
        images, state, instruction = inputs(self.obs)
        x = torch.from_numpy(images).permute(0, 3, 1, 2)[None].float() / 255
        offsets, closed = self.net(x, torch.from_numpy(state)[None], torch.tensor([instruction]))
        joints = state[:JOINTS] + (offsets[0] * self.net.scale).numpy()
        opening = (closed[0] < 0).float().numpy()  # 0 closed, 1 open
        return [{"arm_joint_state": q, "ee_joint_state": g[None]} for q, g in zip(joints, opening)]
