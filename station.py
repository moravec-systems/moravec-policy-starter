"""Run a policy container under a Moravec station's restrictions, on your own machine.

The container gets no network, a read-only filesystem, no Linux capabilities, no root user and
fixed limits. The host reaches the policy server only through `docker exec`. A policy that declares
`model_access` can also reach one hosted model, through a relay on the container's own loopback.
"""
from __future__ import annotations

import base64
import json
import os
import re
import socketserver
import subprocess
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

MEMORY_GB, TMP_GB, PIDS = 32, 4, 1024
NOBODY = "65534:65534"
COMPILE_CACHE = "/moravec-cache"
COMPILE_CACHE_ENV = {
    "JAX_COMPILATION_CACHE_DIR": f"{COMPILE_CACHE}/jax",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE}/torchinductor",
    "TRITON_CACHE_DIR": f"{COMPILE_CACHE}/triton",
    "CUDA_CACHE_PATH": f"{COMPILE_CACHE}/cuda",
}


class StationError(ValueError):
    """A station would refuse this image or container. `code` is stable, `fix` says what to do."""

    def __init__(self, code: str, message: str, fix: str) -> None:
        super().__init__(message)
        self.code, self.fix = code, fix


def inspect_image(image: str) -> dict:
    """The image's Docker metadata; pulls the linux/amd64 image if it is not here yet."""
    inspect = ["docker", "image", "inspect", image]
    result = subprocess.run(inspect, capture_output=True, text=True)
    if result.returncode:
        subprocess.run(["docker", "pull", "--platform", "linux/amd64", image],
                       capture_output=True, text=True, check=True)
        result = subprocess.run(inspect, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)[0]
    if (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise StationError("IMAGE_PLATFORM", f"the image is {info['Os']}/{info['Architecture']}; stations run linux/amd64",
                           "Rebuild with docker build --platform linux/amd64.")
    return info


def station_user(user: str) -> str:
    """Who the container runs as. Only a numeric, non-root USER is kept."""
    match = re.fullmatch(r"(\d+)(?::(\d+))?", user.strip())
    if not match:
        return NOBODY
    uid, gid = int(match[1]), int(match[2] or match[1])
    return f"{uid}:{gid}" if uid and gid else NOBODY


def station_args(info: dict, *, gpus: int = 0) -> list[str]:
    """`docker run` options matching a station, for an image inspected with inspect_image."""
    config = info["Config"]
    user = station_user(config.get("User") or "")
    # Docker refuses a CPU limit above what it has, and stations differ, so there is none here.
    args = ["--platform", "linux/amd64", "--network", "none", "--read-only",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,size={TMP_GB * 1024}m,mode=1777",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--pids-limit", str(PIDS),
            "--memory", f"{MEMORY_GB}g", "--memory-swap", f"{MEMORY_GB}g", "--user", user, "-e", "TMPDIR=/tmp"]
    if user == NOBODY:
        args += ["-e", "HOME=/tmp"]
    if gpus:
        args += ["--gpus", str(gpus)]
        if COMPILE_CACHE not in (config.get("Volumes") or {}):  # a station keeps this between runs
            args += ["--tmpfs", f"{COMPILE_CACHE}:rw,mode=1777"]
            present = {entry.split("=", 1)[0] for entry in config.get("Env") or []}
            for name, value in COMPILE_CACHE_ENV.items():
                if name not in present:
                    args += ["-e", f"{name}={value}"]
    return args


def find_python(container: str) -> str:
    """The interpreter stations use inside the container to reach the policy server."""
    for name in ("python3", "python"):
        if subprocess.run(["docker", "exec", container, name, "-c", ""], capture_output=True).returncode == 0:
            return name
    raise StationError("NO_PYTHON", "the image has no working python3 or python on PATH",
                       "Install Python in the image: a station uses it to connect to the policy server.")


# The policy has no network interface except loopback. Forward one WebSocket
# over docker exec's standard streams so the host runs the same checks as --url.
_FORWARD = """
import os, select, socket, sys
with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as sock:
    while True:
        ready, _, _ = select.select([0, sock], [], [])
        if 0 in ready:
            data = os.read(0, 65536)
            if not data:
                break
            sock.sendall(data)
        if sock in ready:
            data = sock.recv(65536)
            if not data:
                break
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
"""


@contextmanager
def station_url(container: str, port: int, python: str = "python3"):
    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            subprocess.run(["docker", "exec", "-i", container, python, "-c", _FORWARD, str(port)],
                           stdin=self.request, stdout=self.request, stderr=subprocess.DEVNULL)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Forward) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"ws://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join()


# --------------------------------------------------------------------------- #
# Hosted model relay
# --------------------------------------------------------------------------- #

MAX_REQUEST_BYTES = 4 * 1024 * 1024

# An HTTP server on the container's loopback. Each request crosses to the host as one JSON line.
_LISTEN = """
import base64, itertools, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
lock, waiting, ids = threading.Lock(), {}, itertools.count()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args): pass
    def relay(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        slot = [threading.Event(), None]
        with lock:
            key = next(ids)
            waiting[key] = slot
            print(json.dumps([key, self.command, self.path, base64.b64encode(body).decode()]), flush=True)
        slot[0].wait()
        status, data = slot[1][0], base64.b64decode(slot[1][1])
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    do_GET = do_POST = relay

server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler)
server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
print("ready", flush=True)
for line in sys.stdin:
    key, status, data = json.loads(line)
    slot = waiting.pop(key)
    slot[1] = (status, data)
    slot[0].set()
"""


def refused(body, model: str) -> tuple[str, str] | None:
    """Why the platform's relay would refuse a chat completion request, as (code, message)."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return "invalid_request", "send a JSON object with a non-empty messages array"
    if body.get("stream"):
        return "stream_not_supported", "streaming is not available; read the whole completion"
    if "models" in body:
        return "model_fallbacks_not_supported", "every call goes to the evaluation's model"
    if body.get("model") not in (None, model):
        return "model_not_allowed", f"send the model named in MORAVEC_MODEL ({model})"
    for message in body["messages"]:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "image_url":
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                if not re.match(r"data:image/(png|jpe?g|webp|gif);base64,", str(url), re.I):
                    return "remote_image_url", "send images inline as base64 data URLs"
            elif part.get("type") not in ("text", "refusal"):
                return "content_not_supported", f"content parts of type {part.get('type')!r} are not accepted"
    if any(tool.get("type") != "function" for tool in body.get("tools") or []):
        return "tool_not_supported", "only function tools are accepted"
    return None


class ModelRelay:
    """Plays the station's model relay: the key stays on the host and only chat completions pass.

    `base_url` is any OpenAI-compatible endpoint, e.g. https://openrouter.ai/api/v1.
    """

    def __init__(self, base_url: str, model: str, key: str = "", policy_port: int = 6000, max_calls: int = 100) -> None:
        self.base_url, self.model, self._key = base_url.rstrip("/"), model, key
        self.port = 8399 if policy_port != 8399 else 8400
        self.max_calls, self.left = max_calls, 0
        self.open = False  # a station relays calls only while an episode runs
        self.calls, self.errors = 0, []
        self._process = None

    def start_episode(self) -> None:
        self.open, self.left = True, self.max_calls

    def environment(self) -> dict[str, str]:
        return {"MORAVEC_MODEL_BASE_URL": f"http://127.0.0.1:{self.port}/v1", "MORAVEC_MODEL": self.model,
                "MORAVEC_MODEL_API_KEY": "moravec-model-relay", "MORAVEC_MODEL_MAX_CALLS_PER_EPISODE": str(self.max_calls)}

    def start(self, container: str, python: str) -> None:
        self._process = subprocess.Popen(
            ["docker", "exec", "-i", container, python, "-u", "-c", _LISTEN, str(self.port)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if self._process.stdout.readline().strip() != "ready":
            raise StationError("MODEL_RELAY", f"could not listen on port {self.port} in the container: "
                               + self._process.stderr.read()[-300:], f"Leave port {self.port} free in the container.")
        self._lock = threading.Lock()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self._process.stdout:
            threading.Thread(target=self._serve, args=json.loads(line), daemon=True).start()

    def _serve(self, key: int, method: str, path: str, body: str) -> None:
        status, data = self.answer(method, path, base64.b64decode(body))
        try:
            with self._lock:
                self._process.stdin.write(json.dumps([key, status, base64.b64encode(data).decode()]) + "\n")
                self._process.stdin.flush()
        except (OSError, ValueError):
            pass  # the container has stopped

    def answer(self, method: str, path: str, data: bytes) -> tuple[int, bytes]:
        def error(status: int, code: str, message: str) -> tuple[int, bytes]:
            self.errors.append(f"{status} {code}: {message}")
            return status, json.dumps({"error": {"message": message, "type": "invalid_request_error", "code": code}}).encode()

        if (method, path) == ("GET", "/v1/models"):
            return 200, json.dumps({"object": "list", "data": [{"id": self.model, "object": "model"}]}).encode()
        if (method, path) != ("POST", "/v1/chat/completions"):
            return error(404, "route_not_found", f"{method} {path} is not relayed; use POST /v1/chat/completions")
        if len(data) > MAX_REQUEST_BYTES:
            return error(413, "request_too_large", f"a request may be at most {MAX_REQUEST_BYTES} bytes")
        try:
            body = json.loads(data)
        except ValueError:
            body = None
        if problem := refused(body, self.model):
            return error(400, *problem)
        if not self.open:
            return error(409, "no_episode", "model calls are relayed only after the first reset")
        if self.left <= 0:
            return error(403, "model_call_cap_reached", f"this episode has used its {self.max_calls} model calls")
        self.calls, self.left = self.calls + 1, self.left - 1
        headers = {"content-type": "application/json", "user-agent": "moravec-validate"}
        if self._key:
            headers["authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(self.base_url + "/chat/completions",
                                         json.dumps({**body, "model": self.model}).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as reply:
                return 200, reply.read()
        except urllib.error.HTTPError as exc:
            answer = exc.read()
            self.errors.append(f"the model endpoint answered {exc.code}: {answer[:300].decode(errors='replace')}")
            return exc.code, answer
        except OSError as exc:
            return error(502, "model_unreachable", f"could not reach {self.base_url}: {exc}")

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()


def model_relay(manifest: dict, model: str | None, base_url: str | None, key_env: str = "MODEL_API_KEY",
                max_calls: int = 100) -> ModelRelay | None:
    """The relay for a manifest with `model_access`; None for one without. The key is read from the
    environment variable `key_env` on this machine and never enters the container."""
    if not manifest.get("model_access"):
        return None
    if not model or not base_url:
        raise StationError("MODEL_MISSING", "this policy calls a hosted model and none was given",
                           "Pass --model <id> --model-url <OpenAI-compatible base URL>, with the key in MODEL_API_KEY.")
    return ModelRelay(base_url, model, os.environ.get(key_env, ""), manifest["serve"]["port"], max_calls)
