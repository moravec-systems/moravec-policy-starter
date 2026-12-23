"""Fetch the pinned weights at image build time: every file in weights.sha256, at its GCS generation, into openpi's
cache layout (<root>/<bucket>/<object>). Fails on any size or sha256 mismatch (after retries: a dropped connection
can cut a download short), and unless the manifest lists exactly --files files of --bytes bytes in all, so the image
holds exactly these bytes.

    python fetch_weights.py weights.sha256 /opt/openpi-data --files 27 --bytes 12439400056
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import time
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024
ATTEMPTS = 5


def fetch(line: str, root: Path) -> str:
    sha256, size, generation, path = line.split()
    bucket, _, name = path.partition("/")
    url = f"https://storage.googleapis.com/{bucket}/{name}?generation={generation}"
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    problem = "not fetched"
    for attempt in range(1, ATTEMPTS + 1):
        digest, written = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
                while chunk := response.read(CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
                    written += len(chunk)
        except (OSError, http.client.HTTPException) as error:  # IncompleteRead is an HTTPException
            problem = str(error)
        else:
            if written == int(size) and digest.hexdigest() == sha256:
                return path
            # A short or corrupted transfer: fetched again; the same bytes every time means the pin is wrong.
            problem = f"got {written} bytes sha256 {digest.hexdigest()}, expected {size} bytes sha256 {sha256}"
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    raise RuntimeError(f"{path}: {problem}")


def manifest_lines(manifest: Path) -> list[str]:
    return [
        line
        for line in manifest.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--files", type=int, required=True, help="the number of files the manifest must list"
    )
    parser.add_argument("--bytes", type=int, required=True, help="their total size")
    args = parser.parse_args()
    root = args.root
    lines = manifest_lines(args.manifest)
    total = sum(int(line.split()[1]) for line in lines)
    if len(lines) != args.files or total != args.bytes:
        raise SystemExit(
            f"{args.manifest} lists {len(lines)} files of {total} bytes; expected {args.files} files of {args.bytes} bytes"
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for path in pool.map(lambda line: fetch(line, root), lines):
            print(f"verified {path}", flush=True)
    print(f"{len(lines)} files verified into {root}")


if __name__ == "__main__":
    main()
