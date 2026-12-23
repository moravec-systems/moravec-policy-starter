"""One tabletop task in MuJoCo for the two robots Moravec's hosted simulators run.

Task: put the red block on the green plate. It tells you whether a policy's cameras, units, frames
and gripper direction are right. It is not a benchmark, and MuJoCo is not the hosted simulator.

Joint limits, home poses, camera names and rates come from utils/robot/_robot_info.json.
Poses and quaternions are x, y, z and w, x, y, z. Grippers here run from 0 closed to 1 open, as in
the policy interface.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import mujoco
import numpy as np

from moravec_policy.utils.process_data import get_robot_action_dim_info

MODELS = Path(__file__).parent / "models"
TASK = "Put the red block on the green plate."
BLOCK = 0.02  # half size, metres
PLATE_RADIUS = 0.07
WIDTH, HEIGHT = 640, 360

# (x, y, z), quaternion, vertical field of view. Fixed cameras are in the world frame.
RIGS = {
    "franka_panda_robotiq_2f_85": {
        "model": MODELS / "menagerie/franka_emika_panda/panda_nohand.xml",
        "bases": {"arm/": (0, 0, 0)},
        "joints": [f"joint{i}" for i in range(1, 8)],
        "ee": ("attachment", (0, 0, 0, 1)),  # body, and the reported ee frame's rotation in it
        "gains": [(4500, 450)] * 2 + [(3500, 350)] * 2 + [(2000, 200)] * 3,
        "update_hz": 120, "substeps": 8,
        "block": (0.45, 0.10), "plate": (0.45, -0.15),
        "cameras": {
            "wrist": ("arm/attachment", (-0.05303301, -0.053033007, 0.03),
                      (0.208454503, 0.900055609, -0.372815258, -0.086344686), 70),
            "exterior_1": (None, (0.05, 0.57, 0.66), (-0.393058963, -0.195029257, 0.399059863, 0.805120777), 71.5),
            "exterior_2": (None, (1.05, -0.7, 0.75), (0.807305919, 0.440814241, 0.188031542, 0.344360419), 58),
        },
    },
    "dual_i2rt_yam_linear_4310": {
        "model": MODELS / "i2rt/i2rt/robot_models/arm/yam/v1/yam_linear_4310_d405.xml",
        "bases": {"left/": (0, 0.25, 0), "right/": (0, -0.25, 0)},
        "joints": [f"joint{i}" for i in range(1, 7)],
        "ee": ("gripper", (1, 0, 0, 0)),
        "gains": [(80, 5)] * 3 + [(10, 1.5)] * 3,
        "update_hz": 250, "substeps": 4,
        "block": (0.34, 0.16), "plate": (0.34, 0.33),
        "cameras": {
            "overhead": (None, (0.36, 0, 0.95), (0.707018698, -0.011160671, 0.011160671, -0.707018698), 58),
            "overview": (None, (1.15, 0, 0.75), (0.62958132, 0.32191204, 0.32191204, 0.62958132), 58),
            "left_wrist": ("left/camera", (0, 0, 0), (0, 1, 0, 0), 58),
            "right_wrist": ("right/camera", (0, 0, 0), (0, 1, 0, 0), 58),
        },
    },
}
FINGER_TRAVEL = 0.04695  # YAM linear gripper, metres


class Sim:
    def __init__(self, robot: str) -> None:
        self.info = get_robot_action_dim_info(robot)
        self.robot = self.info["id"]
        if self.robot not in RIGS:
            raise ValueError(f"no simulated {robot}; choose one of {sorted(RIGS)}")
        self.rig = RIGS[self.robot]
        if not self.rig["model"].is_file():
            raise FileNotFoundError("robot models are missing; run: python sim/fetch_models.py")
        self.yam = "yam" in self.robot
        self.arms = list(self.rig["bases"])
        self.home = np.concatenate(self.info["home"])
        self.low, self.high = np.concatenate(self.info["position_limits"]).T
        self.speed, self.effort = (np.concatenate(self.info[k]) for k in ("velocity_limits", "effort_limits"))
        # A policy row lasts 1 / control_hz. Joint targets, and a controller, update at update_hz as on
        # the hosted simulators; MuJoCo takes `substeps` finer steps inside each for stable contacts.
        self.control_hz, self.update_hz = self.info["control_hz"], self.rig["update_hz"]
        self.dt = 1 / self.update_hz
        self.steps = round(self.update_hz / self.control_hz)
        self.model = m = self._build()
        self.data, self._ik = mujoco.MjData(m), mujoco.MjData(m)
        self._renderer = None
        names = [prefix + joint for prefix in self.arms for joint in self.rig["joints"]]
        self._q = np.array([m.joint(n).qposadr[0] for n in names])
        self._v = np.array([m.joint(n).dofadr[0] for n in names])
        self._drive = np.array([m.actuator(n).id for n in names])
        self._grip = np.array([m.actuator(prefix + "grip").id for prefix in self.arms])
        self._site = [m.site(prefix + "ee").id for prefix in self.arms]
        size = len(self.rig["joints"])
        self.arm_slices = [slice(i * size, (i + 1) * size) for i in range(len(self.arms))]
        self.reset(0)

    # ---- model ---------------------------------------------------------------------------

    def _build(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec()
        spec.option.timestep = self.dt / self.rig["substeps"]
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
        world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
        world.add_light(pos=[0.6, 0.6, 2.0], dir=[-0.2, -0.3, -1], diffuse=[0.7, 0.7, 0.7])
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], pos=[0, 0, -0.75], rgba=[0.55, 0.56, 0.6, 1])
        world.add_geom(type=box, size=[0.6, 0.8, 0.02], pos=[0.35, 0, -0.02], rgba=[0.72, 0.62, 0.5, 1])
        block = world.add_body(name="block")
        block.add_freejoint(name="block")
        block.add_geom(name="block", type=box, size=[BLOCK] * 3, mass=0.05, rgba=[0.85, 0.1, 0.1, 1],
                       friction=[1.5, 0.01, 0.001], condim=4, solref=[0.005, 1], priority=2)
        plate = world.add_body(name="plate", mocap=True)
        plate.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLATE_RADIUS, 0.003, 0],
                       rgba=[0.15, 0.6, 0.25, 1])
        for prefix, base in self.rig["bases"].items():
            self._add_arm(spec, prefix, base)
        for name, (body, position, quat, fovy) in self.rig["cameras"].items():
            (spec.body(body) if body else world).add_camera(name=name, pos=position, quat=quat, fovy=fovy)
        for body in spec.bodies:  # stands in for the robot's own gravity compensation
            if body.name not in ("world", "block", "plate"):
                body.gravcomp = 1
        for site in spec.sites:
            site.group = 5
        return spec.compile()

    def _add_arm(self, spec: mujoco.MjSpec, prefix: str, base) -> None:
        arm = mujoco.MjSpec.from_file(str(self.rig["model"]))
        for part in [*arm.actuators, *arm.keys]:
            arm.delete(part)
        spec.worldbody.add_frame(pos=base).attach_body(arm.worldbody.first_body(), prefix, "")
        body, quat = self.rig["ee"]
        spec.body(prefix + body).add_site(name=prefix + "ee", quat=quat)
        servo = {"trntype": mujoco.mjtTrn.mjTRN_JOINT, "biastype": mujoco.mjtBias.mjBIAS_AFFINE, "forcelimited": True}
        start = self.arms.index(prefix) * len(self.rig["joints"])
        for i, (joint, (kp, kd)) in enumerate(zip(self.rig["joints"], self.rig["gains"])):
            if self.yam:  # I2RT's file has no armature; these are Menagerie's values for the same motors
                spec.joint(prefix + joint).armature = 0.032 if kp == 80 else 0.0018
            limit = self.effort[start + i]
            spec.add_actuator(name=prefix + joint, target=prefix + joint, gainprm=[kp] + [0] * 9,
                              biasprm=[0, -kp, -kd] + [0] * 7, forcerange=[-limit, limit], **servo)
        if self.yam:
            for finger in ("joint7", "joint8"):
                spec.joint(prefix + finger).armature = 0.1
            spec.add_actuator(name=prefix + "grip", target=prefix + "joint7", gainprm=[2000] + [0] * 9,
                              biasprm=[0, -2000, -150] + [0] * 7, forcerange=[-80, 80], **servo)
            for link in ("link1", "link2"):
                spec.add_exclude(bodyname1=prefix + "base", bodyname2=prefix + link)
        else:
            hand = mujoco.MjSpec.from_file(str(MODELS / "menagerie/robotiq_2f85/2f85.xml"))
            seat = spec.body(prefix + body).add_frame(pos=[0, 0, 0.014], quat=[0.382683448, 0, 0, 0.923879526])
            seat.attach_body(hand.body("base_mount"), prefix + "hand/", "")
            spec.actuator(prefix + "hand/fingers_actuator").name = prefix + "grip"

    # ---- episode -------------------------------------------------------------------------

    def reset(self, seed: int, joints: np.ndarray | None = None) -> None:
        """Start an episode: the arms at home (or `joints`), the block and plate moved up to 3 cm."""
        rng, d, m = np.random.default_rng(seed), self.data, self.model
        mujoco.mj_resetData(m, d)
        d.qpos[self._q] = self.target = np.array(self.home if joints is None else joints, dtype=float)
        if self.yam:
            for prefix in self.arms:
                for finger in ("joint7", "joint8"):
                    d.joint(prefix + finger).qpos = FINGER_TRAVEL
        block, plate = (np.array(self.rig[k]) + rng.uniform(-0.03, 0.03, 2) for k in ("block", "plate"))
        d.joint("block").qpos = [*block, BLOCK, 1, 0, 0, 0]
        d.mocap_pos[m.body("plate").mocapid[0]] = [*plate, 0.003]
        self.gripper_target, self._rest = np.ones(len(self.arms)), 0
        for _ in range(self.update_hz // 4):
            self.step(self.target, self.gripper_target)
        d.time = 0
        self._rest = 0

    def step(self, joints: np.ndarray, gripper: np.ndarray) -> None:
        """One update (1 / update_hz) towards absolute joint positions, inside the joint and speed limits."""
        d = self.data
        limit = self.speed * self.dt
        self.target = np.clip(np.clip(joints, self.low, self.high), self.target - limit, self.target + limit)
        self.gripper_target = np.clip(gripper, 0, 1)
        d.ctrl[self._drive] = self.target
        d.ctrl[self._grip] = self.gripper_target * FINGER_TRAVEL if self.yam else (1 - self.gripper_target) * 255
        mujoco.mj_step(self.model, d, nstep=self.rig["substeps"])
        self._rest = self._rest + 1 if self._resting() else 0

    @property
    def success(self) -> bool:
        """The block has rested on the plate, let go of, for a quarter of a second."""
        return self._rest >= self.update_hz / 4

    def _resting(self) -> bool:
        d, m = self.data, self.model
        block, plate = d.body("block").xpos, d.body("plate").xpos
        if np.linalg.norm(block[:2] - plate[:2]) > PLATE_RADIUS or np.abs(d.joint("block").qvel).max() > 0.05:
            return False
        on_plate = {m.geom("block").id, m.geom("plate").id}
        contacts = [{c.geom1, c.geom2} for c in d.contact if m.geom("block").id in (c.geom1, c.geom2)]
        return on_plate in contacts and all(c == on_plate for c in contacts)

    # ---- what a policy and a controller see ----------------------------------------------

    @property
    def joints(self) -> np.ndarray:
        return self.data.qpos[self._q].copy()

    @property
    def joint_velocity(self) -> np.ndarray:
        return self.data.qvel[self._v].copy()

    @property
    def joint_effort(self) -> np.ndarray:
        return self.data.actuator_force[self._drive].copy()

    @property
    def gripper(self) -> np.ndarray:
        if self.yam:
            opening = [self.data.joint(p + "joint7").qpos[0] / FINGER_TRAVEL for p in self.arms]
        else:
            opening = [1 - self.data.joint(p + "hand/right_driver_joint").qpos[0] / 0.8 for p in self.arms]
        return np.clip(opening, 0, 1)

    def ee_poses(self, joints: np.ndarray | None = None) -> list[np.ndarray]:
        """Each arm's ee pose in its own base frame: x, y, z, qw, qx, qy, qz."""
        d = self._ik
        d.qpos[self._q] = self.joints if joints is None else joints
        mujoco.mj_kinematics(self.model, d)
        poses = []
        for site, base in zip(self._site, self.rig["bases"].values()):
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[site])
            poses.append(np.r_[d.site_xpos[site] - base, quat])
        return poses

    def solve(self, start: np.ndarray, poses: list[np.ndarray], iterations: int = 20) -> np.ndarray:
        """Joint positions near `start` that reach one ee pose per arm (damped least squares)."""
        d, m, q = self._ik, self.model, np.array(start, dtype=float)
        jacp, jacr, rotation, error = np.empty((3, m.nv)), np.empty((3, m.nv)), np.empty(9), np.empty(6)
        for _ in range(iterations):
            d.qpos[self._q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for arm, (site, base) in enumerate(zip(self._site, self.rig["bases"].values())):
                part = self.arm_slices[arm]
                pose = np.asarray(poses[arm], dtype=float)
                mujoco.mju_quat2Mat(rotation, pose[3:] / np.linalg.norm(pose[3:]))
                current, wanted = d.site_xmat[site].reshape(3, 3), rotation.reshape(3, 3)
                error[:3] = pose[:3] + base - d.site_xpos[site]
                error[3:] = sum(np.cross(current[:, k], wanted[:, k]) for k in range(3)) / 2
                mujoco.mj_jacSite(m, d, jacp, jacr, site)
                jacobian = np.concatenate([jacp, jacr])[:, self._v[part]]
                q[part] += jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 4e-4 * np.eye(6), error)
            q = np.clip(q, self.low, self.high)
        return q

    def render(self, camera: str, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self._renderer.update_scene(self.data, camera=camera)
        image = self._renderer.render()
        return image.copy() if (height, width) == image.shape[:2] else cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    def observation(self, interface: dict, instruction: str) -> dict:
        """What a station sends, for a manifest's `interface`."""
        cameras = interface.get("cameras") or {}
        if cameras == "all":
            cameras = {name: (HEIGHT, WIDTH, 3) for name in self.info["cameras"]}
        joints, gripper, poses, state = self.joints, self.gripper, self.ee_poses(), {}
        for i, arm in enumerate(self.arms):
            prefix = arm.replace("/", "_") if len(self.arms) > 1 else ""
            part = self.arm_slices[i]
            fields = {
                "arm_joint_state": joints[part].astype(np.float32),
                "ee_pose": poses[i].astype(np.float32),
                "ee_joint_state": gripper[i : i + 1].astype(np.float32),
            }
            optional = {
                "ee_tcp_offset": np.array(self.info["ee_tcp_offset"][i]),
                "ee_joint_target": self.gripper_target[i : i + 1].astype(np.float32),
                "arm_joint_position_limits": np.array(self.info["position_limits"][i]),
            }
            fields.update({name: optional[name] for name in interface.get("state_fields", [])})
            state.update({prefix + name: value for name, value in fields.items()})
        return {"instruction": instruction, "state": state,
                "vision": {name: {"color": self.render(name, *shape[:2])} for name, shape in cameras.items()}}
