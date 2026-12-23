"""π0.5-DROID with absolute joint-position actions, through Physical Intelligence's openpi.

The checkpoint is openpi's public `pi05_droid_jointpos`. openpi at the pinned
revision has no named config for it, so the inference config is built here from
openpi's DROID recipe: `DroidInputs`/`DroidOutputs`, with joint actions predicted
as deltas from the current state and returned as absolute positions
(`DeltaActions`/`AbsoluteActions` on the seven joints, gripper absolute).
Normalization statistics come from the checkpoint (`assets/droid`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from moravec_policy.model_template import ModelTemplate
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import droid_policy, policy_config
from openpi.training import config as openpi_config

DEFAULT_CAMERAS = {
    "exterior": ["exterior_1", "exterior_image_1_left", "exterior_1_left", "external", "agentview"],
    "wrist": ["wrist", "wrist_image_left", "wrist_left", "hand"],
}


def find_image(vision: dict, names: list[str]) -> np.ndarray:
    for name in names:
        if name in vision:
            camera = vision[name]
            image = camera.get("color", camera.get("rgb")) if isinstance(camera, dict) else camera
            image = np.asarray(image)
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"camera {name} must be an (H, W, 3) uint8 RGB image")
            return image
    raise KeyError(f"no camera among {names}; got {sorted(vision)}")


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        if model_cfg.get("action_type", "joint") != "joint":
            raise ValueError("pi05_droid_jointpos predicts joint positions; set action_type: joint")
        self.cameras = {**DEFAULT_CAMERAS, **(model_cfg.get("cameras") or {})}
        horizon = int(model_cfg.get("action_horizon", 15))
        self.actions_per_chunk = int(model_cfg.get("actions_per_chunk", 15))
        if not 1 <= self.actions_per_chunk <= horizon:
            raise ValueError("actions_per_chunk must be between 1 and action_horizon")
        joints = _transforms.make_bool_mask(7, -1)  # seven joints relative, gripper absolute
        train_config = openpi_config.TrainConfig(
            name="pi05_droid_jointpos",
            model=pi0_config.Pi0Config(pi05=True, action_horizon=horizon),
            data=openpi_config.SimpleDataConfig(
                assets=openpi_config.AssetsConfig(asset_id="droid"),
                data_transforms=lambda model: _transforms.Group(
                    inputs=[droid_policy.DroidInputs(model_type=_model.ModelType.PI05)],
                    outputs=[droid_policy.DroidOutputs()],
                ).push(
                    inputs=[_transforms.DeltaActions(joints)],
                    outputs=[_transforms.AbsoluteActions(joints)],
                ),
                base_config=openpi_config.DataConfig(prompt_from_task=True),
            ),
        )
        self.policy = policy_config.create_trained_policy(train_config, model_cfg["model_path"])
        self.model = self.policy
        self.reset()

    def reset(self):
        self._obs: dict[int, dict[str, Any]] = {}

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._obs = {obs.get("env_idx", i): self._encode(obs) for i, obs in enumerate(obs_list)}

    def _encode(self, obs: dict) -> dict:
        state = obs["state"]
        joints = np.asarray(state["arm_joint_state"], dtype=np.float32).reshape(-1)
        # The starter reports the gripper as 0 closed to 1 open; DROID uses 0 open to 1 closed.
        gripper = 1.0 - np.asarray(state["ee_joint_state"], dtype=np.float32).reshape(-1)
        if joints.shape != (7,) or gripper.shape != (1,):
            raise ValueError("expected a DROID state: 7 joints and 1 gripper value")
        vision = obs.get("vision", {})
        return {
            "observation/exterior_image_1_left": find_image(vision, self.cameras["exterior"]),
            "observation/wrist_image_left": find_image(vision, self.cameras["wrist"]),
            "observation/joint_position": joints,
            "observation/gripper_position": gripper,
            "prompt": str(obs.get("instruction", "")),
        }

    def get_action(self):
        return self.get_action_batch([next(iter(self._obs))] if self._obs else [0])[0]

    def get_action_batch(self, env_idx_list=None):
        indices = list(self._obs) if env_idx_list is None else list(env_idx_list)
        missing = [index for index in indices if index not in self._obs]
        if missing:
            raise ValueError(f"No observation for env_idx {missing}; call update_obs first")
        chunks = []
        for index in indices:  # openpi infers one observation at a time
            actions = np.asarray(self.policy.infer(self._obs[index])["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 8 or not np.isfinite(actions).all():
                raise ValueError(f"unexpected action chunk {actions.shape}")
            chunks.append(
                [
                    {
                        "arm_joint_state": row[:7].copy(),
                        "ee_joint_state": np.clip(1.0 - row[7:8], 0.0, 1.0),
                    }
                    for row in actions[: self.actions_per_chunk]
                ]
            )
        return chunks
