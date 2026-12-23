"""Run a policy in simulation, in the order a station calls it, and save a video of every episode.

    pip install -e '.[sim]' && python sim/fetch_models.py
    python sim/run.py policy/small_franka                               # starts its server here
    python sim/run.py policy/small_franka --image small-franka:local    # its image, under station restrictions
    python sim/run.py policy/small_franka --url wss://example.com       # a server somewhere else
    python sim/run.py policy/small_franka --controller controllers/smooth_joint_position
    python sim/run.py --expert droid                                    # no policy: checks the simulator

The simulation waits for every reply (lockstep), so a slow policy or network does not change the result.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import yaml

from client_server.station_client import PolicyFailed, StationClient
from moravec_policy import station, validate
from sim import HEIGHT, TASK, WIDTH, Sim

ROOT = Path(__file__).resolve().parents[1]


class Video:
    """Every camera side by side at half size, one frame per control step."""

    def __init__(self, path: Path, sim: Sim) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.sim, self.size = sim, (WIDTH // 2, HEIGHT // 2)
        width = self.size[0] * len(sim.info["cameras"])
        self.file = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), sim.control_hz, (width, self.size[1]))

    def add(self) -> None:
        frame = np.concatenate([self.sim.render(c, *self.size[::-1]) for c in self.sim.info["cameras"]], axis=1)
        self.file.write(frame[:, :, ::-1])


def rows(chunk: list[dict], sim: Sim, kind: str) -> np.ndarray:
    """A policy's chunk as rows of the controller interface: grippers there run 0 open to 1 closed."""
    sides = [arm.replace("/", "_") if len(sim.arms) > 1 else "" for arm in sim.arms]
    if kind == "joint_position":
        return np.array([np.concatenate([a[s + "arm_joint_state"] for s in sides]
                                        + [1 - np.clip(a[s + "ee_joint_state"], 0, 1) for s in sides]) for a in chunk], float)
    return np.array([np.concatenate([part for s in sides for part in
                                     (a[s + "ee_pose"], 1 - np.clip(a[s + "ee_joint_state"], 0, 1))]) for a in chunk], float)


def follow(sim: Sim, row: np.ndarray, kind: str) -> None:
    """The built-in controller for one control step."""
    if kind == "joint_position":
        joints, closed = row[: len(sim.home)], row[len(sim.home) :]
    else:
        poses = row.reshape(-1, 8)
        joints, closed = sim.solve(sim.target, poses[:, :7]), poses[:, 7]
    for _ in range(sim.steps):
        sim.step(joints, 1 - closed)


def episode(sim: Sim, client: StationClient, interface: dict, seed: int, seconds: float, controller=None, video=None) -> dict:
    kind = "joint_position" if interface["action_type"] == "joint" else "ee_pose"
    instruction = interface.get("instruction", TASK)
    client.reset(f"episode-{seed}")
    sim.reset(seed)
    if controller:
        controller.activate()
    steps, waited, calls = 0, 0.0, 0
    limit = round(seconds * sim.control_hz)
    while steps < limit and not sim.success:
        client.call("update_obs", sim.observation(interface, instruction))
        started = time.monotonic()
        chunk = client.call("get_action")
        waited, calls = waited + time.monotonic() - started, calls + 1
        report = validate.Report("simulation")
        if not validate.check_chunk(chunk, interface, sim.info, report, "action"):
            raise SystemExit(f"a station would end the episode here: {report.checks[-1].message}")
        targets = rows(chunk, sim, kind)
        if controller:
            controller.follow(targets, kind)
        for index, row in enumerate(targets):
            if controller:
                for _ in range(sim.steps):
                    sim.step(*controller.update())
            else:
                follow(sim, row, kind)
            steps += 1
            if video:
                video.add()
            if sim.success or steps >= limit:
                break
            if index < len(targets) - 1:  # a station also sends what it saw while the chunk ran
                client.call("update_obs", sim.observation(interface, instruction))
    if controller:
        controller.deactivate()
    client.trial_end(success=sim.success, outcome="success" if sim.success else "timeout")
    return {"seed": seed, "success": sim.success, "seconds": round(steps / sim.control_hz, 1), "inferences": calls,
            "ms_per_inference": round(1000 * waited / max(calls, 1))}


@contextmanager
def server(folder: Path, manifest: dict, args):
    """The policy server's URL and, for a policy that calls a hosted model, its relay."""
    if args.url:
        yield args.url, None
        return
    relay = station.model_relay(manifest, args.model, args.model_url, max_calls=args.max_model_calls)
    if args.image:
        report, container = validate.Report(str(folder)), None
        try:
            container, _ = validate.start_container(manifest, args.image, [], report, relay)
            if container is None:
                raise SystemExit(report.checks[-1].message)
            python = station.find_python(container)
            if relay:
                relay.start(container, python)
            with station.station_url(container, manifest["serve"]["port"], python) as url:
                yield url, relay
        finally:
            if relay:
                relay.close()
            validate.stop_container(container)
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    environment = dict(os.environ)
    if relay:  # without a container the server calls the model endpoint itself
        environment |= {"MORAVEC_MODEL_BASE_URL": relay.base_url, "MORAVEC_MODEL": relay.model,
                        "MORAVEC_MODEL_API_KEY": os.environ.get("MODEL_API_KEY", "none"),
                        "MORAVEC_MODEL_MAX_CALLS_PER_EPISODE": str(relay.max_calls)}
    process = subprocess.Popen([sys.executable, str(ROOT / "setup_policy_server.py"), "--config_path",
                                str(folder / "deploy.yml"), "--port", str(port)], cwd=ROOT, env=environment)
    try:
        yield f"ws://127.0.0.1:{port}", None
    finally:
        process.terminate()
        process.wait(20)


def run_expert(sim: Sim, seed: int, seconds: float, video) -> dict:
    from expert import Expert

    sim.reset(seed)
    expert, steps = Expert(sim), 0
    while steps < seconds * sim.control_hz and not sim.success:
        joints, opening = expert.command()
        for _ in range(sim.steps):
            sim.step(joints, opening)
        steps += 1
        if video:
            video.add()
    return {"seed": seed, "success": sim.success, "seconds": round(steps / sim.control_hz, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, nargs="?", help="a folder with moravec-policy.yaml")
    parser.add_argument("--expert", metavar="ROBOT", help="run the scripted teacher on this robot instead")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--image", help="run this image under station restrictions")
    where.add_argument("--url", help="use a server that is already running (token: MORAVEC_POLICY_TOKEN)")
    parser.add_argument("--controller", type=Path, help="a folder with moravec-controller.yaml")
    parser.add_argument("--model", help="hosted model id, for a policy with model_access")
    parser.add_argument("--model-url", help="its OpenAI-compatible base URL (key: MODEL_API_KEY)")
    parser.add_argument("--max-model-calls", type=int, default=100, help="hosted model calls allowed in one episode")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=20, help="simulated time limit per episode")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (args.policy is None) == (args.expert is None):
        parser.error("give a policy folder or --expert ROBOT")
    name = args.policy.resolve().name if args.policy else f"expert-{args.expert}"
    seeds, results = range(args.seed, args.seed + args.episodes), []

    def record(sim: Sim, run) -> None:
        for seed in seeds:
            video = None if args.no_video else Video(args.out / name / f"episode-{seed}.mp4", sim)
            results.append(run(seed, video))
            if video:
                video.file.release()
            print(json.dumps(results[-1]), flush=True)

    if args.expert:
        sim = Sim(args.expert)
        record(sim, lambda seed, video: run_expert(sim, seed, args.seconds, video))
    else:
        folder = args.policy.resolve()
        manifest = yaml.safe_load((folder / "moravec-policy.yaml").read_text())
        interface = manifest["interface"]
        sim = Sim(interface["robot"])
        controller = None
        if args.controller:
            from controller import Controller

            controller = Controller(args.controller.resolve(), sim)
        with server(folder, manifest, args) as (url, relay):
            token, report = os.environ.get("MORAVEC_POLICY_TOKEN"), validate.Report(str(folder))
            if not validate.wait_ready(url, manifest["serve"]["startup_timeout_s"], None, report, token):
                raise SystemExit(report.checks[-1].message)
            with StationClient(url, token=token, timeout_s=780) as client:
                def play(seed, video):
                    if relay:
                        relay.start_episode()
                    try:
                        return episode(sim, client, interface, seed, args.seconds, controller, video)
                    except PolicyFailed as error:  # a station ends the episode here too
                        return {"seed": seed, "success": False, "failed": str(error)}

                record(sim, play)
        if controller:
            print(f"controller update: {np.percentile(controller.update_us, 99):.0f} us at the 99th percentile on this "
                  f"machine (budget {controller.budget_us})")
        if relay:
            print(f"{relay.calls} model calls", *relay.errors[:1])
    print(f"{sum(r['success'] for r in results)} of {len(results)} succeeded" + ("" if args.no_video else f"; videos in {args.out / name}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
