"""The station's rules, checked without Docker."""
import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from client_server.station_client import StationClient
from moravec_policy import station, validate

DEMO = Path("policy/demo_policy")


def image(user="", **config):
    return {"Architecture": "amd64", "Os": "linux", "Config": {"User": user, **config}}


def codes(changes: dict, **options) -> list[str]:
    """Codes of the failed static checks for the demo manifest with these changes."""
    manifest = copy.deepcopy(yaml.safe_load((DEMO / "moravec-policy.yaml").read_text()))
    for key, value in changes.items():
        manifest[key] = {**manifest[key], **value} if isinstance(value, dict) and key in manifest else value
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder, "policy/demo_policy")
        target.mkdir(parents=True)
        (target / "deploy.yml").write_text((DEMO / "deploy.yml").read_text())
        (target / "moravec-policy.yaml").write_text(yaml.safe_dump(manifest))
        return [c.code for c in validate.validate(target, **options).checks if c.status == "fail"]


class ContainerOptions(unittest.TestCase):
    def test_a_station_never_runs_a_policy_as_root(self):
        for user, runs_as in (("", "65534:65534"), ("root", "65534:65534"), ("app", "65534:65534"), ("0", "65534:65534"),
                              ("123:0", "65534:65534"), ("42", "42:42"), ("10001:20002", "10001:20002")):
            with self.subTest(user=user):
                args = station.station_args(image(user))
                self.assertEqual(args[args.index("--user") + 1], runs_as)
                self.assertEqual("HOME=/tmp" in args, runs_as == station.NOBODY)

    def test_restrictions(self):
        args = station.station_args(image())
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertEqual(args[args.index("--cap-drop") + 1], "ALL")
        self.assertIn("--read-only", args)
        self.assertNotIn("--gpus", args)

    def test_compile_cache_only_with_a_gpu_and_never_over_the_images_own(self):
        args = station.station_args(image(Env=["TRITON_CACHE_DIR=/mine"]), gpus=1)
        self.assertIn("CUDA_CACHE_PATH=/moravec-cache/cuda", args)
        self.assertFalse([a for a in args if a.startswith("TRITON_CACHE_DIR")])

    def test_reject_non_amd64(self):
        with patch.object(subprocess, "run") as docker:
            docker.return_value = subprocess.CompletedProcess([], 0, stdout='[{"Os":"linux","Architecture":"arm64"}]')
            with self.assertRaisesRegex(station.StationError, "linux/amd64"):
                station.inspect_image("test")


class StaticChecks(unittest.TestCase):
    def test_what_a_station_refuses(self):
        for name, changes, code in (
            ("demo", {}, None),
            ("robot", {"interface": {"robot": "yamm"}}, "UNKNOWN_ROBOT"),
            ("camera", {"interface": {"cameras": {"cam_head": [360, 640, 3]}}}, "UNKNOWN_CAMERA"),
            ("secrets", {"secrets": ["HF_TOKEN"]}, "SECRETS_UNAVAILABLE"),
            ("schema", {"interface": {"action_type": "torque"}}, "MANIFEST_SCHEMA"),
        ):
            with self.subTest(name):
                self.assertEqual(codes(changes), [code] if code else [])

    def test_an_upload_needs_a_pinned_image(self):
        with patch.object(validate, "start_container") as start:
            self.assertIn("IMAGE_NOT_PINNED", codes({}, submit=True))
            self.assertIn("SUBMIT_OVERRIDE", codes({}, submit=True, image="local"))
            start.assert_not_called()

    def test_every_example_is_valid(self):
        for path in sorted(Path("policy").glob("*/moravec-policy.yaml")):
            with self.subTest(path.parent.name):
                self.assertEqual([c for c in validate.validate(path.parent).checks if c.status == "fail"], [])


class Relay(unittest.TestCase):
    def setUp(self):
        self.relay = station.ModelRelay("http://127.0.0.1:1", "lab/model", max_calls=1)
        self.relay.start_episode()

    def answer(self, body: dict, path="/v1/chat/completions"):
        status, data = self.relay.answer("POST", path, json.dumps(body).encode())
        return status, json.loads(data)["error"]["code"]

    def test_what_the_relay_refuses(self):
        ok = {"messages": [{"role": "user", "content": "hello"}]}
        picture = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        for body, code in (({}, "invalid_request"), ({**ok, "stream": True}, "stream_not_supported"),
                           ({**ok, "model": "other"}, "model_not_allowed"),
                           ({**ok, "tools": [{"type": "web_search"}]}, "tool_not_supported"),
                           ({"messages": [{"role": "user", "content": [picture]}]}, "remote_image_url")):
            with self.subTest(code):
                self.assertEqual(self.answer(body), (400, code))
        self.assertEqual(self.answer(ok, "/v1/embeddings"), (404, "route_not_found"))
        self.assertEqual(self.answer(ok), (502, "model_unreachable"))  # the one call it may make
        self.assertEqual(self.answer(ok), (403, "model_call_cap_reached"))
        self.relay.open = False
        self.assertEqual(self.answer(ok), (409, "no_episode"))

    def test_the_key_stays_outside_the_container(self):
        relay = station.ModelRelay("https://example.com/v1", "lab/model", key="secret-key")
        self.assertNotIn("secret-key", " ".join(relay.environment().values()))

    def test_no_token_over_an_open_connection(self):
        with self.assertRaisesRegex(ValueError, "wss://"):
            StationClient("ws://example.com:6000", token="secret")


if __name__ == "__main__":
    unittest.main()
