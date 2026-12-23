"""Load a controller library (moravec.controller/v1) and call it the way a station does.

The C interface is documented in controllers/smooth_joint_position/third_party/moravec/include/
moravec_controller.h. Here the library runs inside this process, so a crash ends the simulation;
a station runs it in its own process and enforces budget_us.
"""
from __future__ import annotations

import subprocess
import time
from ctypes import CDLL, POINTER, Structure, byref, c_char_p, c_double, c_int, c_uint32, c_uint64, c_void_p
from pathlib import Path

import numpy as np
import yaml

DOUBLES, NAMES = POINTER(c_double), POINTER(c_char_p)


def _struct(name: str, **fields):
    return type(name, (Structure,), {"_fields_": list(fields.items())})


Pose = _struct("Pose", position=c_double * 3, orientation=c_double * 4)
Spec = _struct("Spec", abi_version=c_uint32, embodiment=c_char_p, arm_count=c_uint32, arm_names=NAMES,
               joint_count=c_uint32, joint_names=NAMES, joint_arm=POINTER(c_uint32), position_min=DOUBLES,
               position_max=DOUBLES, velocity_max=DOUBLES, effort_max=DOUBLES, gripper_count=c_uint32,
               rate_hz=c_double, command_kind=c_int)
State = _struct("State", sim_time=c_double, step=c_uint64, joint_position=DOUBLES, joint_velocity=DOUBLES,
                joint_effort=DOUBLES, gripper=DOUBLES, ee_poses=POINTER(Pose))
Target = _struct("Target", kind=c_int, steps=c_uint32, dim=c_uint32, values=DOUBLES, step_dt=c_double,
                 start_time=c_double, revision=c_uint64)
Command = _struct("Command", values=DOUBLES, gripper=DOUBLES)
KINDS = {"joint_position": 1, "ee_pose": 3}


def _doubles(values) -> tuple[np.ndarray, DOUBLES]:
    array = np.ascontiguousarray(values, dtype=np.float64)
    return array, array.ctypes.data_as(DOUBLES)


def build(folder: Path) -> Path:
    """Compile the controller for this machine. Stations need the Linux library instead."""
    out = folder / "build-sim"
    for command in (["cmake", "-S", folder, "-B", out, "-DCMAKE_BUILD_TYPE=Release", "-DMORAVEC_BUILD_TESTS=OFF"],
                    ["cmake", "--build", out]):
        subprocess.run([str(part) for part in command], check=True, stdout=subprocess.DEVNULL)
    return out


class Controller:
    def __init__(self, folder: Path, sim) -> None:
        manifest = yaml.safe_load((folder / "moravec-controller.yaml").read_text())
        if manifest["command"] != "joint_position":
            raise ValueError(f"command: {manifest['command']} is not simulated here; hosted simulators take joint_position")
        from moravec_policy.utils.process_data import get_robot_action_dim_info

        if get_robot_action_dim_info(manifest["embodiment"])["id"] != sim.robot:
            raise ValueError(f"this controller is for {manifest['embodiment']}, not {sim.robot}")
        self.sim, self.accepts = sim, manifest["accepts"]
        self.budget_us, self.update_us = manifest["budget_us"], []
        self.lib = CDLL(str(build(folder) / Path(manifest["library"]).name))
        self.lib.mv_configure.argtypes = [POINTER(Spec), c_char_p, POINTER(c_void_p)]
        self.lib.mv_activate.argtypes = [c_void_p, POINTER(State)]
        self.lib.mv_update.argtypes = [c_void_p, POINTER(State), POINTER(Target), c_double, POINTER(Command)]
        self.lib.mv_deactivate.argtypes = self.lib.mv_cleanup.argtypes = [c_void_p]
        self.lib.mv_deactivate.restype = self.lib.mv_cleanup.restype = None
        self._spec = self._make_spec(manifest["embodiment"])
        self.ctx = c_void_p()
        params = yaml.safe_dump(manifest.get("params") or {}).encode()
        self._check(self.lib.mv_configure(byref(self._spec), params, byref(self.ctx)), "mv_configure")
        self._joints, joints = _doubles(np.zeros(len(sim.home)))
        self._gripper, gripper = _doubles(np.zeros(len(sim.arms)))
        self._out = Command(joints, gripper)

    def _make_spec(self, embodiment: str) -> Spec:
        sim, arms = self.sim, [arm.strip("/").encode() for arm in self.sim.arms]
        joints = [arm + b"/" + joint.encode() for arm in arms for joint in sim.rig["joints"]]
        owner = [i for i in range(len(arms)) for _ in sim.rig["joints"]]
        self._keep = [_doubles(v) for v in (sim.low, sim.high, sim.speed, sim.effort)]
        limits = [pointer for _, pointer in self._keep]
        return Spec(1, embodiment.encode(), len(arms), (c_char_p * len(arms))(*arms), len(joints),
                    (c_char_p * len(joints))(*joints), (c_uint32 * len(joints))(*owner), *limits, len(arms),
                    sim.update_hz, 0)

    def _check(self, status: int, call: str) -> None:
        if status == 0:
            return
        reason = b""
        if hasattr(self.lib, "mv_last_error"):
            self.lib.mv_last_error.argtypes, self.lib.mv_last_error.restype = [c_void_p], c_char_p
            reason = self.lib.mv_last_error(self.ctx) or b""
        raise RuntimeError(f"{call} failed: {reason.decode(errors='replace')}")

    def _state(self) -> State:
        sim = self.sim
        arrays = [_doubles(v) for v in (sim.joints, sim.joint_velocity, sim.joint_effort, 1 - sim.gripper)]
        poses = (Pose * len(sim.arms))(*[Pose(tuple(p[:3]), tuple(p[3:])) for p in sim.ee_poses()])
        state = State(self.step * sim.dt, self.step, *[pointer for _, pointer in arrays], poses)
        state.keep = arrays, poses
        return state

    def activate(self) -> None:
        self.step, self.revision, self._target = 0, 0, Target()
        self._check(self.lib.mv_activate(self.ctx, byref(self._state())), "mv_activate")

    def follow(self, rows: np.ndarray, kind: str) -> None:
        """A new chunk from the policy. Rows end in one value per gripper: 0 open, 1 closed."""
        if kind not in self.accepts:
            raise ValueError(f"the controller accepts {self.accepts}, not {kind}")
        self._rows, values = _doubles(rows)
        self.revision += 1
        self._target = Target(KINDS[kind], *rows.shape, values, 1 / self.sim.control_hz,
                              self.step * self.sim.dt, self.revision)

    def update(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint positions and gripper openings (0 closed, 1 open) for the next update."""
        state = self._state()
        started = time.perf_counter()
        status = self.lib.mv_update(self.ctx, byref(state), byref(self._target), self.sim.dt, byref(self._out))
        self.update_us.append((time.perf_counter() - started) * 1e6)
        self._check(status, "mv_update")
        self.step += 1
        return self._joints, 1 - self._gripper

    def deactivate(self) -> None:
        self.lib.mv_deactivate(self.ctx)
