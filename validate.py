"""Check a policy the way a Moravec station will, before you upload it.

  moravec-validate policy/my_policy                                    # manifest and files only
  moravec-validate policy/my_policy --run --image my-policy:local      # run the image as a station does
  moravec-validate policy/my_policy --submit                           # the same, on the manifest's pinned image
  moravec-validate policy/my_policy --url ws://127.0.0.1:6000          # a server that is already running

--run gives the container what a station gives it: no network, a read-only disk, no root user, fixed
memory. It then resets the policy, sends observations and checks every action. A policy that calls a
hosted model also needs --model and --model-url; put the key in MODEL_API_KEY (it stays on this machine).
A --url server that needs a token gets the one in MORAVEC_POLICY_TOKEN. Use --json for a machine-readable
report. Exits 0 when no check fails. Nothing here moves a robot.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from client_server.station_client import ReplyRefused, StationClient, Unauthorized
from moravec_policy.station import (
    StationError, find_python, inspect_image, model_relay, station_args, station_url, station_user,
)
from moravec_policy.utils.process_data import get_robot_action_dim_info

SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "moravec-policy.v1.json"
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
SECRET_PATTERNS = {
    "OpenAI key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
SCANNED_SUFFIXES = {".py", ".yml", ".yaml", ".json", ".toml", ".txt", ".md", ".sh", ".cfg", ".env", ""}


@dataclass
class Check:
    id: str
    status: str  # pass | fail | warn | skip
    message: str
    code: str | None = None  # stable identifier for failures and warnings
    fix: str | None = None


@dataclass
class Report:
    manifest: str
    checks: list[Check] = field(default_factory=list)

    def add(self, id, status, message, code=None, fix=None):
        self.checks.append(Check(id, status, message, code, fix))
        return status != "fail"

    @property
    def ok(self) -> bool:
        return not any(check.status == "fail" for check in self.checks)

    def to_dict(self) -> dict:
        counts = {status: sum(c.status == status for c in self.checks) for status in ("pass", "fail", "warn", "skip")}
        return {"schema": "moravec.validation/v1", "manifest": self.manifest, "ok": self.ok,
                "summary": counts, "checks": [asdict(c) for c in self.checks]}


# --------------------------------------------------------------------------- #
# Static checks
# --------------------------------------------------------------------------- #

def load_manifest(path: Path, report: Report) -> dict | None:
    try:
        manifest = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        report.add("manifest.parse", "fail", f"cannot read {path}: {error}", "MANIFEST_UNREADABLE",
                   "Make the manifest valid YAML.")
        return None
    try:
        import jsonschema
    except ImportError:
        report.add("manifest.schema", "fail", "jsonschema is not installed", "VALIDATOR_DEPENDENCY",
                   "pip install -e . (the starter depends on jsonschema).")
        return None
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))
    errors = sorted(validator.iter_errors(manifest), key=lambda e: list(e.path))
    if errors:
        for error in errors:
            where = "/".join(str(part) for part in error.path) or "(root)"
            report.add("manifest.schema", "fail", f"{where}: {error.message}", "MANIFEST_SCHEMA",
                       f"Fix '{where}' to match schemas/{SCHEMA_PATH.name}.")
        return None
    report.add("manifest.schema", "pass", f"matches {SCHEMA_PATH.name}")
    return manifest


def static_checks(manifest: dict, manifest_dir: Path, submit: bool, report: Report) -> None:
    if DIGEST_RE.search(manifest["image"]):
        report.add("image.pinned", "pass", "image is pinned by sha256 digest")
    else:
        report.add("image.pinned", "fail" if submit else "warn",
                   f"image '{manifest['image']}' is not pinned by digest", "IMAGE_NOT_PINNED",
                   "Push the image and use registry/repository@sha256:<digest>.")

    interface_checks(manifest["interface"], report)
    if manifest.get("secrets"):
        report.add("manifest.secrets", "fail", f"asks for secrets: {', '.join(manifest['secrets'])}", "SECRETS_UNAVAILABLE",
                   "Stations pass no secrets to policies. Put weights in the image; reach a hosted model with model_access.")

    dockerfile = manifest_dir / "Dockerfile"
    if dockerfile.is_file():
        report.add("files.dockerfile", "pass", "Dockerfile found beside the manifest")
        # Check the JSON exec form used by starter images, ignoring comments and HEALTHCHECK.
        contents = dockerfile.read_text().replace("\\\n", " ")
        commands = re.findall(r"^\s*CMD\s+(\[.*\])\s*$", contents, re.I | re.M)
        if commands:
            try:
                cmd = json.loads(commands[-1])
                if not all(isinstance(arg, str) for arg in cmd):
                    raise ValueError("expected a list of strings")
            except ValueError as error:
                report.add("files.dockerfile", "fail", f"invalid CMD: {error}", "DOCKER_CMD",
                           "Use a JSON array of arguments for CMD.")
            else:
                check_serve_config(cmd, manifest_dir, report, "Dockerfile CMD")
    else:
        report.add("files.dockerfile", "warn", "no Dockerfile beside the manifest", "FILE_MISSING",
                   "Keep the Dockerfile that builds this image next to the manifest.")
    check_serve_config(manifest["serve"]["command"], manifest_dir, report, "serve.command")


def interface_checks(interface: dict, report: Report) -> None:
    """The robot and cameras must be ones a station has."""
    if interface.get("format") == "native":
        report.add("interface.format", "fail", "stations run only the standard interface", "NATIVE_FORMAT",
                   "Convert observations and actions in model.py and describe them under interface.")
        return
    try:
        robot = get_robot_action_dim_info(interface["robot"])
    except ValueError as error:
        report.add("interface.robot", "fail", str(error), "UNKNOWN_ROBOT", "Name a robot from the table in README.md.")
        return
    report.add("interface.robot", "pass", f"robot {interface['robot']!r} is {robot['id']}")
    cameras = interface.get("cameras") or {}
    unknown = [] if cameras == "all" else sorted(set(cameras) - set(robot["cameras"]))
    if unknown:
        report.add("interface.cameras", "fail", f"no camera named {', '.join(unknown)} on {robot['id']}", "UNKNOWN_CAMERA",
                   f"Use {', '.join(robot['cameras'])}, and map them to your model's names in model.py.")
    else:
        report.add("interface.cameras", "pass", f"cameras: {'all' if cameras == 'all' else ', '.join(cameras) or 'none'}")


def check_serve_config(command: list[str], folder: Path, report: Report, source: str) -> None:
    """A copied starter must launch the config and model from its own folder."""
    from moravec_policy.setup_policy_server import parse_args_and_config

    script = next((i for i, arg in enumerate(command) if Path(arg).name == "setup_policy_server.py"), None)
    if script is None:
        return  # custom entry point
    folder = folder.resolve()
    try:
        config, cfg = parse_args_and_config(command[script + 1:], base_dir=folder.parent.parent)
        if config.resolve().parent != folder or cfg["policy_name"] != folder.name:
            raise ValueError(f"{config} selects {cfg['policy_name']!r}, expected {folder.name!r} in {folder}")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, SystemExit) as error:
        report.add("files.config", "fail", f"invalid {source}: {error}", "ADAPTER_CONFIG",
                   "Update both launch commands to use this folder's deploy.yml and set policy_name to the folder name.")
        return
    report.add("files.config", "pass", f"{source} selects {cfg['policy_name']}")


def scan_secrets(manifest_dir: Path, report: Report) -> None:
    leaks = []
    for path in manifest_dir.rglob("*"):
        if not path.is_file() or path.suffix not in SCANNED_SUFFIXES or path.stat().st_size > 1_000_000:
            continue
        if {"checkpoints", ".venv", "__pycache__", ".git"} & set(path.parts):
            continue
        text = path.read_text(errors="ignore")
        leaks += [f"{path.relative_to(manifest_dir)} ({kind})" for kind, pattern in SECRET_PATTERNS.items()
                  if pattern.search(text)]
    if leaks:
        report.add("files.secrets", "fail", "possible credentials in " + ", ".join(leaks), "POSSIBLE_SECRET",
                   "Remove credentials from the folder and revoke them.")
    else:
        report.add("files.secrets", "pass", "no credentials found in the policy folder")

# --------------------------------------------------------------------------- #
# Running the image
# --------------------------------------------------------------------------- #

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_container(manifest: dict, image: str, docker_args: list[str], report: Report, relay=None):
    """Start the image; returns its id and, with custom Docker options, its URL."""
    if shutil.which("docker") is None:
        report.add("run.docker", "fail", "docker is not installed", "DOCKER_MISSING", "Install Docker to use --run.")
        return None, None
    resources, url = manifest["resources"], None
    cmd = ["docker", "run", "-d"]
    try:
        info = inspect_image(image)
        if docker_args:
            port = _free_port()
            cmd += ["-p", f"127.0.0.1:{port}:{manifest['serve']['port']}"]
            if resources["gpu_count"]:
                cmd += ["--gpus", str(resources["gpu_count"])]
            url = f"ws://127.0.0.1:{port}"
            report.add("run.station", "warn", "custom Docker options turn the station restrictions off", "LOCAL_RUN",
                       "Remove --docker-arg to test under station restrictions.")
        else:
            cmd += station_args(info, gpus=resources["gpu_count"])
            wanted, user = info["Config"].get("User") or "", station_user(info["Config"].get("User") or "")
            report.add("run.station", "pass", f"no network, read-only disk, user {user}"
                       + ("" if wanted.split(":")[0] == user.split(":")[0] else f" (the image's USER is {wanted or 'root'})"))
    except (StationError, subprocess.CalledProcessError) as error:
        report.add("run.station", "fail", str(getattr(error, "stderr", None) or error)[-400:],
                   getattr(error, "code", "STATION_IMAGE"),
                   getattr(error, "fix", "Check that the image exists here or can be pulled."))
        return None, None
    if resources.get("shm_size_gb"):
        cmd += [f"--shm-size={resources['shm_size_gb']}g"]
    for name, value in (relay.environment() if relay else {}).items():
        cmd += ["-e", f"{name}={value}"]
    cmd += [*docker_args, image, *manifest["serve"]["command"]]
    started = subprocess.run(cmd, capture_output=True, text=True)
    if started.returncode != 0:
        subprocess.run(["docker", "rm", "-fv", started.stdout.strip()], capture_output=True) if started.stdout.strip() else None
        report.add("run.start", "fail", f"docker run failed: {started.stderr.strip()[-400:]}", "CONTAINER_START",
                   "Check serve.command against the image, and that this machine has the GPUs and memory it asks for.")
        return None, None
    report.add("run.start", "pass", f"started {image}")
    return started.stdout.strip(), url


def container_logs(container: str | None, lines: int = 20) -> str:
    if not container:
        return ""
    logs = subprocess.run(["docker", "logs", "--tail", str(lines), container], capture_output=True, text=True)
    return (logs.stdout + logs.stderr).strip()


# What a container prints when it breaks a station rule, and what to do about it.
_CAUSES = (
    (re.compile(r"read-only file system|Errno 30", re.I), "WRITES_TO_IMAGE",
     "The disk is read-only. Write under /tmp, or declare a VOLUME for a cache."),
    (re.compile(r"name resolution|resolve host|network is unreachable|Name or service not known|nodename nor servname"
                r"|Max retries exceeded|LocalEntryNotFound|couldn't connect to|getaddrinfo", re.I), "NEEDS_NETWORK",
     "Stations have no network. Put weights, tokenizers and configs in the image at build time."),
    (re.compile(r"permission denied|Errno 13", re.I), "NOT_READABLE",
     "Stations never run as root. Make the files readable by any user (chmod -R a+rX)."),
    (re.compile(r"out of memory|CUDA error", re.I), "OUT_OF_MEMORY", "Use a larger GPU or a smaller model."),
)


def explain(text: str, code: str, fix: str) -> tuple[str, str]:
    """The most likely cause of a failure, from what the container printed."""
    for pattern, known, advice in _CAUSES:
        if pattern.search(text):
            return known, advice
    return code, fix


def stop_container(container: str | None) -> None:
    if container:
        subprocess.run(["docker", "rm", "-fv", container], capture_output=True)


def wait_ready(url: str, timeout_s: int, container: str | None, report: Report, token: str | None = None) -> bool:
    started, last = time.monotonic(), ""
    while time.monotonic() - started < timeout_s:
        try:
            with StationClient(url, token=token, timeout_s=60):
                return report.add("serve.ready", "pass", f"the server answered after {time.monotonic() - started:.0f} s")
        except Unauthorized as error:
            return report.add("serve.ready", "fail", str(error), "UNAUTHORIZED", "Set MORAVEC_POLICY_TOKEN to the server's token.")
        except ReplyRefused as error:
            return report.add("serve.ready", "fail", f"the server sent {error}", "REPLY_REFUSED",
                              "Use the server in client_server/, or follow Protocol in INTEGRATION.md.")
        except ValueError as error:  # a URL or token that can never work
            return report.add("serve.ready", "fail", str(error), "BAD_URL", "Check --url.")
        except Exception as error:  # still loading
            last = str(error)
        if container:
            state = json.loads(subprocess.run(["docker", "inspect", "-f", "{{json .State}}", container],
                                              capture_output=True, text=True).stdout or "{}")
            if not state.get("Running"):
                logs = container_logs(container)
                code, fix = explain(logs, "SERVER_EXITED", "Run the image by hand and fix the startup error.")
                if state.get("OOMKilled"):
                    code, fix = "OUT_OF_MEMORY", "The container used more than the station's 32 GB, /tmp included."
                return report.add("serve.ready", "fail", f"the container exited with code {state.get('ExitCode')} before "
                                  f"serving: {logs[-600:]}", code, fix)
        time.sleep(1)
    logs = container_logs(container)
    code, fix = explain(logs, "SERVER_NOT_READY", "Raise serve.startup_timeout_s, or fix the start command and port.")
    return report.add("serve.ready", "fail", f"no server after {timeout_s} s ({last}) {logs[-300:]}".strip(), code, fix)


# --------------------------------------------------------------------------- #
# Contract checks
# --------------------------------------------------------------------------- #

def picture(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """A red block and a green plate on a table. Noise would do for a network, but a language model gives up on it."""
    image = np.full((height, width, 3), (196, 164, 124), dtype=np.uint8)
    size = max(2, height // 14)
    cv2.circle(image, (int(width * 0.65), int(height * 0.6)), size * 2, (40, 150, 60), -1)
    x, y = int(width * 0.4), int(height * 0.5)
    cv2.rectangle(image, (x - size, y - size), (x + size, y + size), (200, 30, 30), -1)
    return np.clip(image + rng.normal(0, 3, (height, width, 1)), 0, 255).astype(np.uint8)


def synthetic_observation(interface: dict, robot: dict, env_idx: int = 0, call: int = 0, last: dict | None = None) -> dict:
    """What a station sends in the declared format: the robot near home, or where the action `last` put it."""
    rng = np.random.default_rng([env_idx, call])
    state, arms = {}, len(robot["arm_dim"])
    for index in range(arms):
        prefix = f"{('left', 'right')[index]}_" if arms > 1 else ""
        limits = np.array(robot["position_limits"][index])
        joints = np.array(robot["home"][index]) + rng.normal(0, 0.02, robot["arm_dim"][index])
        fields = {
            "arm_joint_state": np.clip(joints, *limits.T).astype(np.float32),
            "ee_pose": np.array([0.4, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "ee_joint_state": np.ones(robot["ee_dim"][index], dtype=np.float32),
        }
        optional = {
            "ee_tcp_offset": np.array(robot["ee_tcp_offset"][index]),
            "ee_joint_target": np.ones(robot["ee_dim"][index], dtype=np.float32),
            "arm_joint_position_limits": limits,
        }
        fields.update({name: optional[name] for name in interface.get("state_fields", [])})
        state.update({prefix + name: value for name, value in fields.items()})
    for name, value in (last or {}).items():
        state[name] = np.asarray(value, dtype=np.float32).reshape(-1)
    cameras = interface.get("cameras") or {}
    if cameras == "all":
        cameras = {name: (720, 1280, 3) for name in robot["cameras"]}
    vision = {name: {"color": picture(*shape[:2], rng)} for name, shape in cameras.items()}
    return {"instruction": interface.get("instruction", "Put the red block on the green plate."), "state": state, "vision": vision,
            **({"env_idx": env_idx} if interface.get("batching") else {})}


def check_chunk(chunk, interface: dict, robot: dict, report: Report, label: str) -> bool:
    """Apply a station's rules to one reply of get_action; reports only what is wrong."""
    if not isinstance(chunk, list) or not chunk:
        return report.add(f"{label}.chunk", "fail", f"expected a non-empty list of actions, got {type(chunk).__name__}",
                          "ACTION_CHUNK_TYPE", "get_action must return a list of action dicts.")
    expected = interface["chunk_steps"]
    if expected != "variable" and len(chunk) != expected:
        return report.add(f"{label}.chunk", "fail", f"{len(chunk)} actions returned, interface declares {expected}",
                          "ACTION_CHUNK_LENGTH", "Return chunk_steps actions, or set chunk_steps to the real length.")
    sides = ("left", "right")[: len(robot["arm_dim"])]
    expected_keys = {}
    for index, side in enumerate(sides):
        prefix = f"{side}_" if len(sides) > 1 else ""
        if interface["action_type"] == "joint":
            expected_keys[f"{prefix}arm_joint_state"] = robot["arm_dim"][index]
        else:
            expected_keys[f"{prefix}ee_pose"] = 7
        expected_keys[f"{prefix}ee_joint_state"] = robot["ee_dim"][index]
    gripper_out = 0
    for step, action in enumerate(chunk):
        if not isinstance(action, dict) or set(action) != set(expected_keys):
            got = sorted(action) if isinstance(action, dict) else type(action).__name__
            return report.add(f"{label}.keys", "fail", f"step {step} has keys {got}, expected {sorted(expected_keys)}",
                              "ACTION_KEYS", f"Return exactly the {interface['action_type']} action keys for this robot.")
        for key, size in expected_keys.items():
            try:
                if action[key] is None or isinstance(action[key], (str, bytes, dict)):
                    raise TypeError(type(action[key]).__name__)
                value = np.asarray(action[key], dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as error:
                return report.add(f"{label}.numbers", "fail", f"step {step} {key} is not numbers: {error}",
                                  "ACTION_NOT_NUMERIC", "Return a flat array of real numbers for every key.")
            if value.shape != (size,):
                return report.add(f"{label}.shapes", "fail", f"step {step} {key} has shape {value.shape}, expected ({size},)",
                                  "ACTION_SHAPE", "Match the robot's dimensions in utils/robot/_robot_info.json.")
            if not np.isfinite(value).all():
                return report.add(f"{label}.finite", "fail", f"step {step} {key} contains NaN or inf",
                                  "ACTION_NOT_FINITE", "Every action value must be finite.")
            if key.endswith("ee_joint_state") and ((value < -1e-3) | (value > 1 + 1e-3)).any():
                gripper_out += 1
            if key.endswith("ee_pose") and np.linalg.norm(value[3:]) < 1e-9:
                return report.add(f"{label}.quaternion", "fail", f"step {step} {key} has a zero quaternion",
                                  "QUATERNION_ZERO", "Return unit quaternions as [qw, qx, qy, qz].")
    if gripper_out:
        report.add(f"{label}.gripper", "warn", f"{gripper_out} gripper values outside [0, 1]", "GRIPPER_RANGE",
                   "Gripper commands are 0 closed to 1 open; the evaluator clips values outside that range.")
    return True


def describe_chunk(chunk: list) -> str:
    return f"{len(chunk)} actions of {', '.join(sorted(chunk[0]))}"


def contract_checks(manifest: dict, manifest_dir: Path, url: str, report: Report, container: str | None = None,
                    relay=None, token: str | None = None) -> None:
    interface = manifest["interface"]
    robot = get_robot_action_dim_info(interface["robot"])
    try:
        with StationClient(url, token=token, timeout_s=120 if relay is None else 780) as client:
            if client.policy_name and client.policy_name not in (manifest_dir.resolve().name, "submission"):
                report.add("contract.adapter", "fail", f"server loaded {client.policy_name!r}", "WRONG_ADAPTER",
                           "Start the adapter named by the policy folder.")
                return
            latencies = []
            for episode in range(2):  # a station keeps the container for every episode of an evaluation
                client.reset(f"check-{episode}")
                last = None
                if relay is not None:
                    relay.start_episode()
                for call in range(3 if episode == 0 else 1):
                    client.call("update_obs", synthetic_observation(interface, robot, call=len(latencies), last=last))
                    started = time.monotonic()
                    chunk = client.call("get_action")
                    latencies.append(time.monotonic() - started)
                    if not check_chunk(chunk, interface, robot, report, f"contract.call{len(latencies)}"):
                        return
                    for last in chunk[:-1][:3]:  # sent while the chunk runs
                        client.call("update_obs", synthetic_observation(interface, robot, call=len(latencies), last=last))
                    last = chunk[-1]
                client.trial_end(success=False, outcome="timeout")
            report.add("contract.actions", "pass", describe_chunk(chunk))
            report.add("contract.episodes", "pass", f"{len(latencies)} chunks over two episodes, all valid")
            first, rest = latencies[0], float(np.median(latencies[1:]))
            report.add("contract.latency", "pass", f"get_action took {first * 1000:.0f} ms at first and {rest * 1000:.0f} ms after")
            if interface["batching"]:
                client.reset("check-batch")
                client.call("update_obs_batch", [synthetic_observation(interface, robot, i) for i in (0, 1)])
                chunks = client.call("get_action_batch", [1, 0])
                if not isinstance(chunks, list) or len(chunks) != 2:
                    report.add("contract.batch", "fail", "get_action_batch([1, 0]) did not return two chunks",
                               "BATCH_UNSUPPORTED", "Implement batching, or set interface.batching to false.")
                    return
                if not all(check_chunk(chunk, interface, robot, report, f"contract.batch{i}") for i, chunk in enumerate(chunks)):
                    return
                report.add("contract.batch", "pass", "batched observations and actions for two environments")
            client.expect_silence(0.5)
    except ReplyRefused as error:
        report.add("contract.reply", "fail", f"the server sent {error}", "REPLY_REFUSED",
                   "Send one MessagePack reply per request, with plain numeric arrays.")
    except Exception as error:
        if relay is not None and "gave up" in str(error):
            report.add("contract.call", "warn", str(error)[:600], "POLICY_GAVE_UP",
                       "The policy ended the episode itself. These pictures are drawn, so finish the check with sim/run.py --image.")
            return
        text = f"{error}\n{container_logs(container)}"
        code, fix = explain(text, "POLICY_CALL_FAILED", "Find the traceback in the policy's output and fix it.")
        report.add("contract.call", "fail", f"{type(error).__name__}: {str(error)[:600]}", code, fix)
    if relay is not None:
        if relay.errors:
            report.add("model.calls", "fail", f"{len(relay.errors)} model calls failed: {relay.errors[0]}", "MODEL_CALL_FAILED",
                       "Fix the request, the model id or the key.")
        elif relay.calls:
            report.add("model.calls", "pass", f"{relay.calls} calls to {relay.model}")
        else:
            report.add("model.calls", "warn", "the policy never called the hosted model", "MODEL_UNUSED",
                       "Read MORAVEC_MODEL_BASE_URL, MORAVEC_MODEL and MORAVEC_MODEL_API_KEY from the environment.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def validate(target: Path, url: str | None = None, run: bool = False, image: str | None = None,
             docker_args: list[str] | None = None, submit: bool = False, model: str | None = None,
             model_url: str | None = None) -> Report:
    manifest_path = target / "moravec-policy.yaml" if target.is_dir() else target
    report = Report(str(manifest_path))
    manifest = load_manifest(manifest_path, report)
    scan_secrets(manifest_path.parent, report)  # always, even when the manifest is invalid
    if manifest is None:
        return report
    static_checks(manifest, manifest_path.parent, submit, report)
    if submit:
        if url or image or docker_args:
            report.add("run.station", "fail", "submission must run the manifest image unchanged",
                       "SUBMIT_OVERRIDE", "Remove --url, --image and --docker-arg for --submit.")
        run = True
    relay = None
    if run:
        try:
            relay = model_relay(manifest, model, model_url)
        except StationError as error:
            report.add("model.access", "fail", str(error), error.code, error.fix)
    if not report.ok:
        return report
    if not (url or run):
        report.add("contract", "skip", "the policy was not run; add --run --image <image>")
        return report
    token = os.environ.get("MORAVEC_POLICY_TOKEN") if url else None
    container = None
    try:
        python = "python3"
        if run:
            container, url = start_container(manifest, image or manifest["image"], docker_args or [], report, relay)
            if container is None:
                return report
            try:
                python = find_python(container)
                if relay is not None:
                    relay.start(container, python)
            except StationError as error:
                if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container],
                                  capture_output=True, text=True).stdout.strip() == "true":
                    report.add("run.python", "fail", str(error), error.code, error.fix)
                    return report
                # The container has already exited; wait_ready says why.
        with nullcontext(url) if url else station_url(container, manifest["serve"]["port"], python) as address:
            if wait_ready(address, manifest["serve"]["startup_timeout_s"], container, report, token):
                contract_checks(manifest, manifest_path.parent, address, report, container, relay, token)
    finally:
        if relay is not None:
            relay.close()
        stop_container(container)
    return report


def print_report(report: Report) -> None:
    marks = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "skip": "SKIP"}
    print(f"Validating {report.manifest}")
    for check in report.checks:
        print(f"  {marks[check.status]}  {check.id}: {check.message}")
        if check.status in ("fail", "warn") and check.fix:
            print(f"        {check.code}: {check.fix}")
    summary, ran = report.to_dict()["summary"], any(c.id == "contract.episodes" for c in report.checks)
    stationlike = any(c.id == "run.station" and c.status == "pass" for c in report.checks)
    if report.ok and ran and stationlike:
        print("This image runs under station restrictions.")
    print(("OK" if report.ok else "FAILED") + f" ({summary['pass']} passed, {summary['fail']} failed, "
          f"{summary['warn']} warnings, {summary['skip']} skipped)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="moravec-validate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path, help="policy folder containing moravec-policy.yaml, or the manifest itself")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--url", help="test an already running policy server, e.g. ws://127.0.0.1:6000")
    mode.add_argument("--run", action="store_true", help="start the image with docker, test it, then remove it")
    parser.add_argument("--image", help="with --run, use this local image instead of the manifest's")
    parser.add_argument("--docker-arg", action="append", default=[],
                        help="extra docker run argument, e.g. --docker-arg=-v --docker-arg=/data/weights:/weights:ro")
    parser.add_argument("--submit", action="store_true", help="test the pinned manifest image under station restrictions (implies --run)")
    parser.add_argument("--model", help="hosted model id, for a manifest with model_access")
    parser.add_argument("--model-url", help="its OpenAI-compatible base URL, e.g. https://openrouter.ai/api/v1")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    if args.image and not args.run:
        parser.error("--image requires --run")
    report = validate(args.target, args.url, args.run, args.image, args.docker_arg, args.submit, args.model, args.model_url)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
