"""Real containers, good and deliberately broken, under station restrictions.

Needs Docker, so it runs only when asked:

    MORAVEC_CONTAINER_TESTS=1 python -m unittest tests.test_containers -v

Each case adds a few lines to the demo policy. `expect` is the code moravec-validate must report, or
None for a container a station would run.
"""
import copy
import os
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from moravec_policy import validate

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "policy/demo_policy"
BASE = "moravec-demo-policy:test"


@dataclass
class Case:
    expect: str | None
    model: str = ""  # appended to the demo policy's model.py
    docker: str = ""  # appended to its Dockerfile
    manifest: dict = field(default_factory=dict)  # changes to its manifest


CASES = {
    "demo": Case(None),
    "writes_to_tmp": Case(None, "open('/tmp/cache', 'w').write('x')"),
    "named_user_runs_as_nobody": Case(None, "import os; assert os.getuid() == 65534", "USER root\nRUN useradd app\nUSER app"),
    "end_effector_actions": Case(None, manifest={"interface": {"action_type": "ee"}},
                                 docker="USER root\nRUN sed -i 's/action_type: joint/action_type: ee/' policy/demo_policy/deploy.yml\nUSER 10001"),
    "writes_to_image": Case("WRITES_TO_IMAGE", "open('/app/cache', 'w')"),
    "downloads_at_start": Case("NEEDS_NETWORK", "import urllib.request; urllib.request.urlopen('https://huggingface.co')"),
    "downloads_on_first_action": Case("NEEDS_NETWORK", """
class Model(Model):
    def get_action(self):
        import urllib.request
        urllib.request.urlopen('https://huggingface.co')"""),
    "weights_only_root_can_read": Case("NOT_READABLE", "open('/weights')",
                                       "USER root\nRUN echo x > /weights && chmod 600 /weights\nUSER 10001"),
    "needs_root": Case("SERVER_EXITED", "import os; assert os.getuid() == 0, 'run me as root'", "USER root"),
    "crashes_at_start": Case("SERVER_EXITED", "raise RuntimeError('no checkpoint')"),
    "wrong_port": Case("SERVER_NOT_READY", manifest={"serve": {"port": 7000, "startup_timeout_s": 5}}),
    "no_python": Case("NO_PYTHON", docker="USER root\nRUN cp -r /usr/local /opt/py && rm /usr/local/bin/python*\nUSER 10001",
                      manifest={"serve": {"command": ["sleep", "60"]}}),
    "wrong_chunk_length": Case("ACTION_CHUNK_LENGTH", manifest={"interface": {"chunk_steps": 16}}),
    "wrong_robot_dimensions": Case("ACTION_KEYS", manifest={"interface": {"robot": "yam_bimanual"}}),
    "fails_on_second_episode": Case("POLICY_CALL_FAILED", """
class Model(Model):
    def __init__(self, cfg):
        self.resets = 0
        super().__init__(cfg)
    def reset(self):
        self.resets += 1
        assert self.resets < 3, 'state left over from the first episode'
        super().reset()"""),
    "reply_too_large": Case("REPLY_REFUSED", """
class Model(Model):
    def get_action(self):
        chunk = super().get_action()
        chunk[0]['arm_joint_state'] = np.zeros((1024, 1024))
        return chunk"""),
    "text_in_actions": Case("REPLY_REFUSED", """
class Model(Model):
    def get_action(self):
        return [{**a, 'ee_joint_state': np.array(['open'])} for a in super().get_action()]"""),
    "extra_action_key": Case("ACTION_KEYS", """
class Model(Model):
    def get_action(self):
        chunk = super().get_action()
        chunk[0]['debug'] = {'value': 0.8}
        return chunk"""),
    "nan_action": Case("ACTION_NOT_FINITE", """
class Model(Model):
    def get_action(self):
        return [{**a, 'ee_joint_state': np.array([np.nan])} for a in super().get_action()]"""),
}


def merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in changes.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) else value
    return out


def build_base() -> None:
    subprocess.run(["docker", "build", "-q", "--platform", "linux/amd64", "-f", str(DEMO / "Dockerfile"), "-t", BASE, str(ROOT)],
                   check=True, capture_output=True)


def build(name: str, case: Case) -> str:
    image = f"moravec-case-{name.replace('_', '-')}:test"
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "extra.py").write_text(case.model + "\n")
        Path(folder, "Dockerfile").write_text(
            f"FROM {BASE}\nCOPY --chmod=644 extra.py /tmp/extra.py\nUSER root\n"
            f"RUN cat /tmp/extra.py >> policy/demo_policy/model.py\nUSER 10001:10001\n{case.docker}\n")
        subprocess.run(["docker", "build", "-q", "--platform", "linux/amd64", "-t", image, folder], check=True, capture_output=True)
    return image


def manifest(case: Case) -> dict:
    return merge(yaml.safe_load((DEMO / "moravec-policy.yaml").read_text()), case.manifest)


@unittest.skipUnless(os.environ.get("MORAVEC_CONTAINER_TESTS"), "set MORAVEC_CONTAINER_TESTS=1 to run real containers")
class ContainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_base()

    def test_cases(self):
        for name, case in CASES.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                target = Path(folder, "policy/demo_policy")
                target.mkdir(parents=True)
                for file in ("Dockerfile", "deploy.yml"):
                    (target / file).write_text((DEMO / file).read_text())
                (target / "moravec-policy.yaml").write_text(yaml.safe_dump(manifest(case)))
                report = validate.validate(target, run=True, image=build(name, case))
                failed = [c for c in report.checks if c.status == "fail"]
                print(f"  {name}: {failed[0].code + ': ' + failed[0].message.splitlines()[-1][:110] if failed else 'runs'}")
                self.assertEqual([c.code for c in failed], [case.expect] if case.expect else [])


if __name__ == "__main__":
    unittest.main()
