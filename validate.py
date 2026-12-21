"""Validate a policy submission: its moravec-policy.yaml manifest and, optionally, the running policy.

  moravec-validate policy/demo_policy                         # manifest and files only
  moravec-validate policy/demo_policy --url ws://127.0.0.1:6000   # plus a running server
  moravec-validate policy/demo_policy --run --image moravec-demo-policy:local   # start the image, then test it

Use --submit to run the pinned image under station restrictions. Use --json for a machine-readable report.
Exits 0 when no check fails. Nothing here executes actions on hardware.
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

import numpy as np
import yaml

from moravec_policy.station import station_args, station_url

SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "moravec-policy.v1.json"
ROBOTS_PATH = Path(__file__).resolve().parent / "utils" / "robot" / "_robot_info.json"
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
# Optional debug values on the first action of a chunk. Same rules as Moravec's robot API
# (moravec.robot.debug): the station records them with the act that ran the chunk.
DEBUG_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")
DEBUG_NAME_MAX = 48
DEBUG_MAX_NAMES = 32
DEBUG_MAX_ELEMENTS = 4096
DEBUG_MAX_TOTAL = 16384
DEBUG_MAX_RANK = 4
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

    interface = manifest["interface"]
    if interface.get("format") != "native":
        robots = json.loads(ROBOTS_PATH.read_text())
        if interface["robot"] in robots:
            report.add("interface.robot", "pass", f"robot '{interface['robot']}' is registered")
        else:
            report.add("interface.robot", "fail", f"unknown robot '{interface['robot']}'", "UNKNOWN_ROBOT",
                       f"Use one of {sorted(robots)}, or add the robot to utils/robot/_robot_info.json.")
    else:
        check = manifest_dir / interface["check"]
        if check.is_file() and check.resolve().is_relative_to(manifest_dir.resolve()):
            report.add("interface.check", "pass", f"native check script {interface['check']} exists")
        else:
            report.add("interface.check", "fail", f"native check script {check} not found", "FILE_MISSING",
                       "Point interface.check at a script that tests a running server.")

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
                   "Remove credentials from files; list variable names under 'secrets' and pass values at run time.")
    else:
        report.add("files.secrets", "pass", "no credentials found in the policy folder")

# --------------------------------------------------------------------------- #
# Running the image
# --------------------------------------------------------------------------- #

def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_container(manifest: dict, image: str, docker_args: list[str], report: Report):
    if shutil.which("docker") is None:
        report.add("run.docker", "fail", "docker is not installed", "DOCKER_MISSING", "Install Docker to use --run.")
        return None, None
    missing = [name for name in manifest.get("secrets", []) if name not in os.environ]
    if missing:
        report.add("run.secrets", "fail", f"secrets not set in this environment: {', '.join(missing)}",
                   "SECRET_MISSING", "Export each listed variable before running; values are passed by name.")
        return None, None
    resources = manifest["resources"]
    cmd = ["docker", "run", "-d"]
    url = None
    if docker_args:
        port = _free_port()
        cmd += ["-p", f"127.0.0.1:{port}:{manifest['serve']['port']}"]
        url = f"ws://127.0.0.1:{port}"
        report.add("run.station", "warn", "custom Docker options enable local mode", "LOCAL_RUN",
                   "Remove --docker-arg to test under station restrictions.")
    else:
        try:
            cmd += station_args(image)
        except (ValueError, subprocess.CalledProcessError) as error:
            report.add("run.station", "fail", str(getattr(error, "stderr", None) or error)[-400:],
                       "STATION_IMAGE", "Check Docker access and the linux/amd64 image reference.")
            return None, None
    if resources["gpu_count"]:
        cmd += ["--gpus", str(resources["gpu_count"])]
    if resources.get("shm_size_gb"):
        cmd += [f"--shm-size={resources['shm_size_gb']}g"]
    for name in manifest.get("secrets", []):
        cmd += ["-e", name]
    cmd += [*docker_args, image, *manifest["serve"]["command"]]
    started = subprocess.run(cmd, capture_output=True, text=True)
    if started.returncode != 0:
        report.add("run.start", "fail", f"docker run failed: {started.stderr.strip()[-400:]}", "CONTAINER_START",
                   "Check that the image exists locally or can be pulled, and that resources are available.")
        return None, None
    report.add("run.start", "pass", f"started {image}")
    return started.stdout.strip(), url


def stop_container(container: str | None) -> None:
    if container:
        subprocess.run(["docker", "rm", "-fv", container], capture_output=True)


def wait_ready(url: str, timeout_s: int, container: str | None, report: Report) -> bool:
    from websockets.sync.client import connect

    deadline, last = time.monotonic() + timeout_s, ""
    while time.monotonic() < deadline:
        try:
            with connect(url, open_timeout=3):
                return report.add("serve.ready", "pass", f"policy server accepted a connection at {url}")
        except Exception as error:  # still loading
            last = str(error)
        if container and subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container],
                                        capture_output=True, text=True).stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "20", container], capture_output=True, text=True)
            return report.add("serve.ready", "fail", "container exited before serving: " + (logs.stderr or logs.stdout)[-600:],
                              "SERVER_EXITED", "Run the image by hand and fix the startup error.")
        time.sleep(2)
    return report.add("serve.ready", "fail", f"no server at {url} after {timeout_s}s ({last})", "SERVER_NOT_READY",
                      "Raise serve.startup_timeout_s or fix the server start command and port.")


# --------------------------------------------------------------------------- #
# Contract checks
# --------------------------------------------------------------------------- #

def synthetic_observation(interface: dict, robot: dict, env_idx: int = 0) -> dict:
    """An observation in the declared format; values are plausible, never meaningful."""
    rng = np.random.default_rng(env_idx)
    state = {}
    for index, side in enumerate(("left", "right")[: len(robot["arm_dim"])]):
        prefix = f"{side}_" if len(robot["arm_dim"]) > 1 else ""
        state[f"{prefix}arm_joint_state"] = np.zeros(robot["arm_dim"][index], dtype=np.float32)
        state[f"{prefix}ee_pose"] = np.array([0.0, 0.3 * (1 - 2 * index), 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        state[f"{prefix}ee_joint_state"] = np.ones(robot["ee_dim"][index], dtype=np.float32)
    vision = {name: {"color": rng.integers(0, 256, tuple(shape), dtype=np.uint8)}
              for name, shape in interface["cameras"].items()}
    return {"env_idx": env_idx, "instruction": interface.get("instruction", "Pick up the block."),
            "state": state, "vision": vision}


def debug_problem(debug) -> str | None:
    """Why a chunk's debug map breaks the rules, or None."""
    if not isinstance(debug, dict):
        return f"debug must be a dict of name to numbers, got {type(debug).__name__}"
    if len(debug) > DEBUG_MAX_NAMES:
        return f"debug has {len(debug)} names; at most {DEBUG_MAX_NAMES}"
    total = 0
    for name, value in debug.items():
        if not isinstance(name, str) or len(name) > DEBUG_NAME_MAX or not DEBUG_NAME_RE.match(name):
            return f"debug name {name!r} must be lowercase words of [a-z0-9_], optionally joined by dots, at most {DEBUG_NAME_MAX} characters"
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as error:
            return f"debug {name!r} is not numeric: {error}"
        if array.dtype != np.bool_ and not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
            return f"debug {name!r} must be numeric, got dtype {array.dtype}"
        if array.ndim > DEBUG_MAX_RANK:
            return f"debug {name!r} has rank {array.ndim}; at most {DEBUG_MAX_RANK}"
        if array.size > DEBUG_MAX_ELEMENTS:
            return f"debug {name!r} has {array.size} elements; at most {DEBUG_MAX_ELEMENTS}"
        total += array.size
    if total > DEBUG_MAX_TOTAL:
        return f"debug has {total} elements in total; at most {DEBUG_MAX_TOTAL}"
    return None


def check_chunk(chunk, interface: dict, robot: dict, report: Report, label: str) -> bool:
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
    debug = None
    for step, action in enumerate(chunk):
        if isinstance(action, dict) and "debug" in action:
            if step > 0:
                return report.add(f"{label}.debug", "fail", f"step {step} carries debug values",
                                  "ACTION_DEBUG_STEP", "Put the chunk's debug values on its first action only.")
            action = {key: value for key, value in action.items() if key != "debug"}
            debug = chunk[0]["debug"]
            if problem := debug_problem(debug):
                return report.add(f"{label}.debug", "fail", problem, "ACTION_DEBUG",
                                  "See INTEGRATION.md, Debug values.")
        if not isinstance(action, dict) or set(action) != set(expected_keys):
            got = sorted(action) if isinstance(action, dict) else type(action).__name__
            return report.add(f"{label}.keys", "fail", f"step {step} has keys {got}, expected {sorted(expected_keys)}",
                              "ACTION_KEYS", f"Return exactly the {interface['action_type']} action keys for this robot.")
        for key, size in expected_keys.items():
            value = np.asarray(action[key], dtype=np.float64)
            if value.shape != (size,):
                return report.add(f"{label}.shapes", "fail", f"step {step} {key} has shape {value.shape}, expected ({size},)",
                                  "ACTION_SHAPE", "Match the robot's dimensions in utils/robot/_robot_info.json.")
            if not np.isfinite(value).all():
                return report.add(f"{label}.finite", "fail", f"step {step} {key} contains NaN or inf",
                                  "ACTION_NOT_FINITE", "Every action value must be finite.")
            if key.endswith("ee_joint_state") and ((value < -1e-3) | (value > 1 + 1e-3)).any():
                gripper_out += 1
            if key.endswith("ee_pose") and abs(np.linalg.norm(value[3:]) - 1) > 1e-3:
                return report.add(f"{label}.quaternion", "fail", f"step {step} {key} quaternion has norm {np.linalg.norm(value[3:]):.4f}",
                                  "QUATERNION_NOT_UNIT", "Return unit quaternions as [qw, qx, qy, qz].")
    report.add(f"{label}.actions", "pass", f"{len(chunk)} actions with keys {sorted(expected_keys)}, correct shapes, finite")
    if debug is not None:
        report.add(f"{label}.debug", "pass", f"debug values {sorted(debug)}")
    if gripper_out:
        report.add(f"{label}.gripper", "warn", f"{gripper_out} gripper values outside [0, 1]", "GRIPPER_RANGE",
                   "Gripper commands are 0 closed to 1 open; the evaluator clips values outside that range.")
    return True


def contract_checks(manifest: dict, manifest_dir: Path, url: str, report: Report,
                    container: str | None = None) -> None:
    interface = manifest["interface"]
    if interface.get("format") == "native":
        script = manifest_dir / interface["check"]
        if container:
            loopback = f"ws://127.0.0.1:{manifest['serve']['port']}"
            result = subprocess.run(["docker", "exec", "-i", container, "python", "-", "--url", loopback],
                                    input=script.read_text(), capture_output=True, text=True)
        else:
            result = subprocess.run([sys.executable, str(script), "--url", url], capture_output=True, text=True)
        tail = (result.stdout + result.stderr).strip().splitlines()[-3:]
        report.add("native.check", "pass" if result.returncode == 0 else "fail",
                   f"{interface['check']}: " + " | ".join(tail), None if result.returncode == 0 else "NATIVE_CHECK_FAILED",
                   None if result.returncode == 0 else "Run the check script by hand against the server and fix the failure.")
        return

    from client_server.model_client import WsModelClient

    robot = json.loads(ROBOTS_PATH.read_text())[interface["robot"]]
    timeout = max(60, manifest["serve"]["startup_timeout_s"])
    try:
        with WsModelClient(url=url, evaluation_id="moravec-validate", trial_id="contract",
                           request_timeout_s=timeout) as client:
            if client.policy_name and client.policy_name != manifest_dir.resolve().name:
                report.add("contract.adapter", "fail", f"server loaded {client.policy_name!r}", "WRONG_ADAPTER",
                           "Start the adapter named by the policy folder.")
                return
            client.call("reset")
            report.add("contract.reset", "pass", "reset accepted")
            latencies = []
            for call in range(3):
                client.call("update_obs", obs=synthetic_observation(interface, robot))
                started = time.monotonic()
                chunk = client.call("get_action")
                latencies.append(time.monotonic() - started)
                if not check_chunk(chunk, interface, robot, report, f"contract.call{call + 1}"):
                    return
            report.add("contract.latency", "pass", f"get_action took {latencies[0] * 1000:.0f} ms on the first call "
                       f"(includes warm-up) and {np.median(latencies[1:]) * 1000:.0f} ms median on the next two")
            if interface["batching"]:
                client.call("update_obs_batch", obs=[synthetic_observation(interface, robot, 0),
                                                     synthetic_observation(interface, robot, 1)])
                chunks = client.call("get_action_batch", obs=[1, 0])
                if not isinstance(chunks, list) or len(chunks) != 2:
                    report.add("contract.batch", "fail", "get_action_batch([1, 0]) did not return two chunks",
                               "BATCH_UNSUPPORTED", "Implement batching, or set interface.batching to false.")
                else:
                    for index, chunk in enumerate(chunks):
                        if not check_chunk(chunk, interface, robot, report, f"contract.batch{index}"):
                            return
                    report.add("contract.batch", "pass", "batched observations and actions for two environments")
            client.call("reset")
            report.add("contract.reset_after", "pass", "reset after actions accepted")
    except Exception as error:
        report.add("contract.call", "fail", f"{type(error).__name__}: {str(error)[:400]}", "POLICY_CALL_FAILED",
                   "The server rejected or failed a call; check its logs for the traceback.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def validate(target: Path, url: str | None = None, run: bool = False, image: str | None = None,
             docker_args: list[str] | None = None, submit: bool = False) -> Report:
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
    if run and not docker_args and manifest.get("local_only"):
        report.add("run.station", "fail", "this example requires a network connection", "LOCAL_ONLY",
                   "Use --url with a local server. Station policies must run offline.")
    if not report.ok:
        return report
    if not (url or run):
        report.add("contract", "skip", "no running policy tested; add --url or --run")
        return report
    container = None
    try:
        if run:
            container, url = start_container(manifest, image or manifest["image"], docker_args or [], report)
            if container is None:
                return report
        endpoint = nullcontext(url) if url else station_url(container, manifest["serve"]["port"])
        with endpoint as address:
            if wait_ready(address, manifest["serve"]["startup_timeout_s"], container, report):
                contract_checks(manifest, manifest_path.parent, address, report, container)
    finally:
        stop_container(container)
    return report


def print_report(report: Report) -> None:
    marks = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "skip": "SKIP"}
    print(f"Validating {report.manifest}")
    for check in report.checks:
        print(f"  {marks[check.status]}  {check.id}: {check.message}")
        if check.status in ("fail", "warn") and check.fix:
            print(f"        {check.code}: {check.fix}")
    summary = report.to_dict()["summary"]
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
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    if args.image and not args.run:
        parser.error("--image requires --run")
    report = validate(args.target, args.url, args.run, args.image, args.docker_arg, args.submit)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
