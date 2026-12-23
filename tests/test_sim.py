"""The simulator, its scripted teacher, the small model and the sample controller."""
import importlib.util
import sys
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
READY = importlib.util.find_spec("mujoco") and (ROOT / "sim/models").is_dir()


@unittest.skipUnless(READY, "needs pip install -e '.[sim]' and python sim/fetch_models.py")
class SimulatorTests(unittest.TestCase):
    def test_the_teacher_finishes_and_a_still_arm_does_not(self):
        import run
        from sim import Sim

        for robot in ("droid", "yam_bimanual"):
            with self.subTest(robot):
                sim = Sim(robot)
                results = [run.run_expert(sim, seed, 20, None)["success"] for seed in range(3)]
                self.assertEqual(results, [True] * 3)
                sim.reset(0)
                for _ in range(100):
                    sim.step(sim.home, np.ones(len(sim.arms)))
                self.assertFalse(sim.success)

    def test_observations_match_what_the_checker_sends(self):
        from moravec_policy.utils.process_data import get_robot_action_dim_info
        from moravec_policy.validate import synthetic_observation
        from sim import Sim

        for robot, camera in (("droid", "wrist"), ("yam_bimanual", "overhead")):
            interface = {"robot": robot, "action_type": "joint", "cameras": {camera: [90, 160, 3]}, "batching": False,
                         "state_fields": ["ee_tcp_offset", "ee_joint_target", "arm_joint_position_limits"]}
            sim = Sim(robot)
            sim.reset(0)
            seen = sim.observation(interface, "Move.")
            sent = synthetic_observation(interface, get_robot_action_dim_info(robot))
            for group in ("state", "vision"):
                self.assertEqual(set(seen[group]), set(sent[group]))
            for name, value in sent["state"].items():
                self.assertEqual((seen["state"][name].shape, seen["state"][name].dtype), (value.shape, value.dtype), name)
            self.assertEqual(seen["vision"][camera]["color"].shape, (90, 160, 3))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_the_small_model_with_and_without_the_sample_controller(self):
        import run

        for extra in ([], ["--controller", str(ROOT / "controllers/smooth_joint_position")]):
            with self.subTest(extra), unittest.mock.patch.object(
                    sys, "argv", ["run.py", str(ROOT / "policy/small_franka"), "--episodes", "3", "--no-video", *extra]), \
                    unittest.mock.patch("builtins.print") as printed:
                self.assertEqual(run.main(), 0)
                self.assertIn("3 of 3 succeeded", str(printed.call_args_list[-1]))


if __name__ == "__main__":
    unittest.main()
