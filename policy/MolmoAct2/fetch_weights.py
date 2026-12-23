"""Fetch the pinned model snapshot at image build time: every file in weights.sha256, from a Hugging Face repository
at one commit, into a local directory the model loads with no network. Fails on any size or sha256 mismatch (after
retries: a dropped connection can cut a download short), and unless the manifest lists exactly --files files of
--bytes bytes in all, so the image holds exactly these bytes. Standard library only.

    python fetch_weights.py weights.sha256 /opt/models/molmoact2-yam \
        --repo allenai/MolmoAct2-BimanualYAM --revision <40-hex commit> --files 20 --bytes 21781414659
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024
ATTEMPTS = 5


def fetch(line: str, root: Path, repo: str, revision: str) -> str:
    sha256, size, path = line.split()
    if path.startswith("/") or ".." in path.split("/"):
        raise ValueError(f"{path}: not a path inside the snapshot")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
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
    parser.add_argument("--repo", required=True, help="the Hugging Face repository, owner/name")
    parser.add_argument("--revision", required=True, help="the commit to fetch (40 hex characters)")
    parser.add_argument(
        "--files", type=int, required=True, help="the number of files the manifest must list"
    )
    parser.add_argument("--bytes", type=int, required=True, help="their total size")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit(f"--revision must be a commit (40 hex characters), not {args.revision!r}")
    lines = manifest_lines(args.manifest)
    total = sum(int(line.split()[1]) for line in lines)
    if len(lines) != args.files or total != args.bytes:
        raise SystemExit(
            f"{args.manifest} lists {len(lines)} files of {total} bytes; expected {args.files} files of {args.bytes} bytes"
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for path in pool.map(lambda line: fetch(line, args.root, args.repo, args.revision), lines):
            print(f"verified {path}", flush=True)
    print(f"{len(lines)} files verified into {args.root}")


if __name__ == "__main__":
    main()
