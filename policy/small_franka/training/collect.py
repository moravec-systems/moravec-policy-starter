"""Demonstrations for small_franka, made in simulation by the scripted teacher in sim/expert.py.

While the teacher works, its hand drifts and is sometimes shoved. Each sample is what the policy
would see and the teacher's next 8 clean commands from there, so the policy learns to recover.

    python policy/small_franka/training/collect.py      # about 800 episodes, 1.5 GB in training/data
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "sim"))

from expert import PICK, PLACE, WHOLE, Expert
from sim import PLATE_RADIUS, Sim

from moravec_policy.policy.small_franka.model import CHUNK, INSTRUCTIONS, inputs

OUT = HERE / "data"
FIRST_SEED = 1000  # lower seeds are for evaluation
BATCH = 20


class Recorder:
    def __init__(self) -> None:
        self.interface = yaml.safe_load((HERE.parent / "moravec-policy.yaml").read_text())["interface"]
        self.sim = Sim(self.interface["robot"])
        self.expert = Expert(self.sim)

    def drive(self, command) -> None:
        for _ in range(self.sim.steps):
            self.sim.step(*command)

    def lesson(self, task: int) -> np.ndarray:
        """The teacher's next commands from here. Leaves the simulation as it was."""
        sim, copy = self.sim, mujoco.MjData(self.sim.model)
        mujoco.mj_copyData(copy, sim.model, sim.data)
        kept, rows = (sim.target, sim.gripper_target, sim._rest), []
        for _ in range(CHUNK):
            command = self.expert.command(task)
            rows.append(np.concatenate(command))
            self.drive(command)
        mujoco.mj_copyData(sim.data, sim.model, copy)
        sim.target, sim.gripper_target, sim._rest = kept
        return np.array(rows)

    def start(self, seed: int, rng: np.random.Generator, task: int) -> None:
        """A new scene. Half the time the arm starts somewhere else than home."""
        joints = None
        if task != PLACE and rng.random() < 0.5:
            tip = np.array([rng.uniform(0.32, 0.58), rng.uniform(-0.25, 0.28), rng.uniform(0.08, 0.36)])
            joints = self.expert.reach(self.sim.home, tip, self.expert.down, 200)
        self.sim.reset(seed, joints)
        if task == PLACE:  # begins holding the block somewhere above the table
            for _ in range(rng.integers(35, 60)):
                self.drive(self.expert.command(PICK))
            shift = np.array([*rng.uniform(-0.05, 0.05, 2), rng.uniform(-0.04, 0.08)]) / 4
            for _ in range(10):
                self.drive(self.expert.command(PICK, shift))

    def episode(self, seed: int) -> tuple[list, bool]:
        rng = np.random.default_rng([seed, 0])
        task = int(rng.choice([WHOLE, WHOLE, PICK, PLACE]))
        self.start(seed, rng, task)
        samples, push, done, step = [], np.zeros(3), 0, 0
        shaky = rng.random() < 0.7  # some demonstrations are clean
        while step < 330 and done < 24:
            samples.append((*inputs(self.sim.observation(self.interface, INSTRUCTIONS[task])), self.lesson(task)))
            steps = rng.integers(3, CHUNK + 1)
            if shaky:  # drift, and now and then a shove of a few centimetres
                push = 0.6 * push + rng.normal(0, 0.006, 3)
                if rng.random() < 0.06:
                    push = rng.normal(0, 0.035, 3)
            for _ in range(steps):
                self.drive(self.expert.command(task, push))
            step += steps
            done = done + steps if self.finished(task) else 0
        return samples, done > 0

    def finished(self, task: int) -> bool:
        block, plate = (self.sim.data.body(name).xpos for name in ("block", "plate"))
        if task == PICK:
            return block[2] > 0.12
        placed = np.linalg.norm(block[:2] - plate[:2]) < PLATE_RADIUS and block[2] < 0.03
        return bool(placed and self.sim.gripper[0] > 0.9)


def work(first: int) -> tuple[int, int]:
    """One file of BATCH episodes."""
    recorder, samples, good = Recorder(), [], 0
    for seed in range(first, first + BATCH):
        rows, ok = recorder.episode(seed)
        samples += rows
        good += ok
    images, states, tasks, actions = (np.stack(column) for column in zip(*samples))
    np.savez(OUT / f"{first}.npz", images=images, states=states, tasks=tasks, actions=actions.astype(np.float32))
    return good, len(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    todo = [s for s in range(FIRST_SEED, FIRST_SEED + args.episodes, BATCH) if not (OUT / f"{s}.npz").exists()]
    with mp.get_context("spawn").Pool(args.workers) as pool:  # run again to continue after an interruption
        for good, samples in pool.imap_unordered(work, todo):
            print(f"{good} of {BATCH} episodes ended in success, {samples} samples", flush=True)
