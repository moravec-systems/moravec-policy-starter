"""A scripted teacher that is told where the block and plate are.

It checks the simulator (`run.py --expert`) and makes the demonstrations small_franka trains on. It
decides from the current state only, so it recovers from wherever it is. No policy sees what it sees.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim import BLOCK, PLATE_RADIUS, Sim

WHOLE, PICK, PLACE = range(3)
UP = 0.14  # travel height above the table, metres


class Expert:
    def __init__(self, sim: Sim) -> None:
        self.sim = sim
        self.tool = np.array(sim.info["ee_tcp_offset"][0])
        self.base = np.array(list(sim.rig["bases"].values())[0], dtype=float)
        self.idle = sim.ee_poses(sim.home)[1:]
        home = self._matrix(sim.ee_poses(sim.home)[0])
        axis, want = home @ self.tool / np.linalg.norm(self.tool), np.array([0, 0, -1.0])
        v = np.cross(axis, want)
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        self.down = (np.eye(3) + k + k @ k / (1 + axis @ want)) @ home  # nearest straight-down grasp
        self.holding = 0.28 if sim.yam else 0.45  # how closed each gripper is around the block
        kp, kd = np.array(sim.rig["gains"]).T
        self.lag = float(np.median(kd / kp)) + 0.5 / sim.control_hz  # how far the arm trails its target, seconds

    @staticmethod
    def _matrix(pose: np.ndarray) -> np.ndarray:
        out = np.empty(9)
        mujoco.mju_quat2Mat(out, pose[3:])
        return out.reshape(3, 3)

    def goal(self, tip: np.ndarray, opening: float, task: int) -> tuple[np.ndarray, float]:
        """Where the fingertips should head, in the world, and the gripper opening."""
        body, closed = self.sim.data.body, 1 - opening
        block, plate = body("block").xpos.copy(), body("plate").xpos.copy()
        on_plate = np.linalg.norm(block[:2] - plate[:2]) < PLATE_RADIUS - 0.015 and block[2] < BLOCK + 0.02
        if on_plate and task != PICK:  # let go, then rise clear of it
            if closed > 0.15:
                return tip, 1
            return np.array([*(tip[:2] if tip[2] < UP - 0.03 else plate[:2]), UP]), 1
        if np.linalg.norm(tip - block) < 0.02 and closed > self.holding:  # holding it
            if task == PICK:
                return np.array([*tip[:2], UP + BLOCK]), 0
            away = np.linalg.norm(tip[:2] - plate[:2])
            if tip[2] < UP - 0.04 and away > 0.03:
                return np.array([*(tip[:2] + 0.15 * (plate[:2] - tip[:2])), UP + BLOCK]), 0
            return np.array([*plate[:2], 0.030 + np.clip((away - 0.008) * 5, 0, UP)]), 0
        away = np.linalg.norm(tip[:2] - block[:2])
        if away < 0.010 and tip[2] - block[2] < 0.010:
            return block, 0
        height = block[2] + np.clip((away - 0.005) * 5, 0, UP)
        if tip[2] < height - 0.02:  # low and off to the side: rise first
            return np.array([*tip[:2], UP + BLOCK]), 1
        return np.array([*block[:2], height]), 1

    def command(self, task: int = WHOLE, push=(0, 0, 0)) -> tuple[np.ndarray, np.ndarray]:
        """Joint targets and gripper openings for the next control step; `push` shifts the hand."""
        sim, now = self.sim, self.sim.joints
        pose = sim.ee_poses(now)[0]
        rotation = self._matrix(pose)
        tip = self.base + pose[:3] + rotation @ self.tool
        goal, opening = self.goal(tip, sim.gripper[0], task)
        far = np.linalg.norm(goal - tip)
        speed = min(np.clip(4 * far, 0.03, 0.28), far / self.lag)  # m/s, slower near the goal
        tip = tip + (goal - tip) / max(far, 1e-9) * speed * self.lag + push
        u, _, vt = np.linalg.svd(0.6 * rotation + 0.4 * self.down)
        return self.reach(now, tip, u @ vt), np.r_[opening, np.ones(len(self.idle))]

    def reach(self, start: np.ndarray, tip: np.ndarray, rotation: np.ndarray, iterations: int = 12) -> np.ndarray:
        """Joints near `start` that put the first arm's fingertips at `tip`."""
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        joints = self.sim.solve(start, [np.r_[tip - self.base - rotation @ self.tool, quat], *self.idle], iterations)
        size = self.sim.arm_slices[0].stop
        return np.r_[joints[:size], self.sim.home[size:]]
