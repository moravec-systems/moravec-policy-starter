"""NVIDIA GR00T N1.7-DROID: joint-position chunks for a single Franka arm.

Follows NVIDIA's DROID example (Isaac-GR00T examples/DROID/main_gr00t.py). The
checkpoint's embodiment `oxe_droid_relative_eef_relative_joint` reads two cameras
(exterior 1, wrist), a 17-D state (end effector as xyz + rotation-6D, gripper,
seven joints) and the instruction, and predicts 40 steps; its processor turns the
relative joint predictions back into absolute joint positions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gr00t.policy import Gr00tPolicy
from moravec_policy.model_template import ModelTemplate
from PIL import Image

EMBODIMENT = "oxe_droid_relative_eef_relative_joint"
LANGUAGE_KEY = "annotation.language.language_instruction"
# DROID's end-effector rotation is post-multiplied by this to match the OXE DROID
# training data (from NVIDIA's DROID example).
DROID_EEF_ROTATION_CORRECT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64)
DEFAULT_CAMERAS = {
    "exterior": ["exterior_1", "exterior_image_1_left", "exterior_1_left", "external"],
    "wrist": ["wrist", "wrist_image_left", "wrist_left", "hand"],
}


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def eef_9d(ee_pose: np.ndarray) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> [x, y, z, rot6d] in the DROID training convention."""
    pose = np.asarray(ee_pose, dtype=np.float64).reshape(7)
    rotation = quat_to_matrix(pose[3:]) @ DROID_EEF_ROTATION_CORRECT
    return np.concatenate([pose[:3], rotation[:2, :].reshape(6)]).astype(np.float32)


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fit inside (height, width) keeping the aspect ratio, padding with black."""
    source = Image.fromarray(image)
    scale = min(width / source.width, height / source.height)
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    canvas = Image.new("RGB", (width, height))
    canvas.paste(
        source.resize(size, Image.BILINEAR), ((width - size[0]) // 2, (height - size[1]) // 2)
    )
    return np.asarray(canvas)


def find_image(vision: dict, names: list[str]) -> np.ndarray:
    for name in names:
        if name in vision:
            camera = vision[name]
            image = np.asarray(
                camera.get("color", camera.get("rgb")) if isinstance(camera, dict) else camera
            )
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"camera {name} must be an (H, W, 3) uint8 RGB image")
            return image
    raise KeyError(f"no camera among {names}; got {sorted(vision)}")


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        if model_cfg.get("action_type", "joint") != "joint":
            raise ValueError("this adapter returns joint positions; set action_type: joint")
        self.cameras = {**DEFAULT_CAMERAS, **(model_cfg.get("cameras") or {})}
        self.image_size = tuple(model_cfg.get("image_size", (180, 320)))
        self.actions_per_chunk = int(model_cfg.get("actions_per_chunk", 8))
        self.policy = Gr00tPolicy(
            model_path=str(model_cfg["model_path"]),
            embodiment_tag=model_cfg.get("embodiment_tag", EMBODIMENT),
            device=model_cfg.get("device", "cuda"),
            strict=True,
        )
        self.model = self.policy
        self.horizon = len(self.policy.modality_configs["action"].delta_indices)
        if not 1 <= self.actions_per_chunk <= self.horizon:
            raise ValueError(f"actions_per_chunk must be between 1 and {self.horizon}")
        self.reset()

    def reset(self):
        self._obs: dict[int, dict] = {}
        if hasattr(self, "policy"):
            self.policy.reset()

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._obs = {
            int(obs.get("env_idx", i)): self._encode(obs) for i, obs in enumerate(obs_list)
        }

    def _encode(self, obs: dict) -> dict:
        state = obs["state"]
        joints = np.asarray(state["arm_joint_state"], dtype=np.float32).reshape(-1)
        # The starter reports the gripper as 0 closed to 1 open; DROID uses 0 open to 1 closed.
        gripper = 1.0 - np.asarray(state["ee_joint_state"], dtype=np.float32).reshape(-1)
        if joints.shape != (7,) or gripper.shape != (1,):
            raise ValueError("expected a DROID state: 7 joints and 1 gripper value")
        vision = obs.get("vision", {})
        height, width = self.image_size
        exterior = resize_with_pad(find_image(vision, self.cameras["exterior"]), height, width)
        wrist = resize_with_pad(find_image(vision, self.cameras["wrist"]), height, width)
        return {
            "video": {  # (batch, time, H, W, C)
                "exterior_image_1_left": exterior[None, None],
                "wrist_image_left": wrist[None, None],
            },
            "state": {  # (batch, time, dim)
                "eef_9d": eef_9d(state["ee_pose"])[None, None],
                "gripper_position": gripper[None, None],
                "joint_position": joints[None, None],
            },
            "language": {LANGUAGE_KEY: [[str(obs.get("instruction", ""))]]},
        }

    def get_action(self):
        return self.get_action_batch([next(iter(self._obs))] if self._obs else [0])[0]

    def get_action_batch(self, env_idx_list=None):
        indices = list(self._obs) if env_idx_list is None else list(env_idx_list)
        missing = [index for index in indices if index not in self._obs]
        if missing:
            raise ValueError(f"No observation for env_idx {missing}; call update_obs first")
        chunks = []
        for index in indices:
            action, _ = self.policy.get_action(self._obs[index])
            joints = np.asarray(action["joint_position"], dtype=np.float32)[0]
            gripper = np.asarray(action["gripper_position"], dtype=np.float32)[0]
            if joints.shape != (self.horizon, 7) or gripper.shape != (self.horizon, 1):
                raise ValueError(f"unexpected action shapes {joints.shape}, {gripper.shape}")
            if not (np.isfinite(joints).all() and np.isfinite(gripper).all()):
                raise ValueError("non-finite actions")
            chunks.append(
                [
                    {
                        "arm_joint_state": joints[t].copy(),
                        "ee_joint_state": np.clip(1.0 - gripper[t], 0.0, 1.0),
                    }
                    for t in range(self.actions_per_chunk)
                ]
            )
        return chunks
