"""Download the pinned public robot models the simulator uses (about 150 MB) into sim/models/.

    python sim/fetch_models.py
"""
import subprocess
from pathlib import Path

MODELS = Path(__file__).parent / "models"
SOURCES = {
    "menagerie": ("https://github.com/google-deepmind/mujoco_menagerie",
                  "0b8773ab17a2472e819ac366cd9f73d4df352435", ["franka_emika_panda", "robotiq_2f85"]),
    "i2rt": ("https://github.com/i2rt-robotics/i2rt",
             "1276f63d640eb45c226efd3dc08430b810372e94", ["i2rt/robot_models"]),
}


def fetch() -> None:
    for name, (url, commit, folders) in SOURCES.items():
        target = MODELS / name
        done = target / ".complete"
        if done.is_file() and done.read_text() == commit:
            continue
        target.mkdir(parents=True, exist_ok=True)

        def git(*args):
            subprocess.run(["git", "-C", str(target), *args], check=True)

        git("init", "-q")
        git("sparse-checkout", "set", *folders)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", url, commit)
        git("-c", f"remote.origin.url={url}", "-c", "remote.origin.promisor=true",
            "-c", "remote.origin.partialclonefilter=blob:none", "checkout", "-q", "--force", "FETCH_HEAD")
        done.write_text(commit)
        print(f"{name}: {commit[:12]} in {target}")


if __name__ == "__main__":
    fetch()
