import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from moravec_policy import station, validate


class StationTests(unittest.TestCase):
    def test_station_user_and_filesystem(self):
        for user in ("", "root", "0", "123:0", "65534:65534", "42"):
            with self.subTest(user=user), patch.object(subprocess, "run") as docker:
                info = {"Architecture": "amd64", "Os": "linux", "Config": {"User": user}}
                docker.return_value = subprocess.CompletedProcess([], 0, stdout=json.dumps([info]))
                args = station.station_args("test")
                self.assertIn("--read-only", args)
                self.assertEqual(args[args.index("--network") + 1], "none")
                self.assertIn("/tmp:rw,mode=1777", args)
                fallback = user not in ("65534:65534", "42")
                self.assertEqual("--user" in args, fallback)
                self.assertEqual("HOME=/tmp" in args, fallback)

    def test_reject_non_amd64(self):
        with patch.object(subprocess, "run") as docker:
            docker.return_value.stdout = '[{"Os":"linux","Architecture":"arm64"}]'
            docker.return_value.returncode = 0
            with self.assertRaisesRegex(ValueError, "linux/amd64"):
                station.station_args("test")

    def test_local_and_unpinned_submissions_stop_before_docker(self):
        with patch.object(validate, "start_container") as start:
            demo = Path("policy/demo_policy")
            report = validate.validate(demo, submit=True, image="local")
            self.assertIn("IMAGE_NOT_PINNED", [c.code for c in report.checks])
            self.assertIn("SUBMIT_OVERRIDE", [c.code for c in report.checks])
            report = validate.validate(Path("policy/GPT_6_Astra_Direct_EEF"), run=True)
            self.assertIn("LOCAL_ONLY", [c.code for c in report.checks])
            start.assert_not_called()
