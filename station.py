"""Run station checks over a container's private loopback interface."""
from __future__ import annotations

import json
import re
import socketserver
import subprocess
import threading
from contextlib import contextmanager


def station_args(image: str) -> list[str]:
    """Match the station's image platform, numeric USER and writable paths."""
    inspect = ["docker", "image", "inspect", image]
    result = subprocess.run(inspect, capture_output=True, text=True)
    if result.returncode:
        subprocess.run(["docker", "pull", "--platform", "linux/amd64", image],
                       capture_output=True, text=True, check=True)
        result = subprocess.run(inspect, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)[0]
    if (info["Os"], info["Architecture"]) != ("linux", "amd64"):
        raise ValueError("Build the station image for linux/amd64.")
    args = ["--platform", "linux/amd64", "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,mode=1777", "-e", "TMPDIR=/tmp"]
    user = info["Config"].get("User") or ""
    if not re.fullmatch(r"[1-9][0-9]*(:[1-9][0-9]*)?", user):
        args += ["--user", "65534:65534", "-e", "HOME=/tmp"]
    return args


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
def station_url(container: str, port: int):
    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            subprocess.run(["docker", "exec", "-i", container, "python", "-c", _FORWARD, str(port)],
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
