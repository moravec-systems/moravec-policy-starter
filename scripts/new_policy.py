"""Create a self-contained starter adapter without copying weights or local files."""
import argparse
from pathlib import Path
import re


def create_policy(root: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name):
        raise ValueError("Use a lowercase letter followed by up to 62 lowercase letters, digits or underscores.")
    template = root / "policy/demo_policy"
    dest = root / "policy" / name
    dest.mkdir()
    for filename in ("__init__.py", "model.py", "deploy.py", "deploy.yml", "Dockerfile", "moravec-policy.yaml"):
        text = (template / filename).read_text()
        (dest / filename).write_text(text.replace("demo_policy", name).replace("demo-policy", name.replace("_", "-")))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    try:
        print(create_policy(Path(__file__).resolve().parents[1], args.name))
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
