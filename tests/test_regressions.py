"""Exercise the public CLI, WebSocket server and evaluator without model weights."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from client_server.model_client import WsModelClient
from client_server.protocol.exceptions import WsError
from client_server.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from scripts.new_policy import create_policy
from client_server.model_server import PolicyServer, PolicyServerConfig
from moravec_policy import validate
from moravec_policy.policy.demo_policy.model import Model
from moravec_policy.policy.GPT_6_Astra_Direct_EEF.deploy import eval_one_episode_batch
from moravec_policy.utils.process_data import (
    get_robot_action_dim_info, pack_robot_state, unpack_robot_state,
)

ROOT = Path.cwd()
DEMO = ROOT / "policy/demo_policy"
CONFIG = {"env_cfg_type": "yam", "action_type": "joint"}


@asynccontextmanager
async def serve(model, name="demo_policy"):
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0, policy_name=name))
    await server.start()
    try:
        yield server.url
    finally:
        await server.stop()


async def cli(url, path=DEMO):
    return await asyncio.to_thread(
        subprocess.run, [sys.executable, "-m", "moravec_policy.validate",
                         str(path), "--url", url, "--json"],
        capture_output=True, text=True, timeout=15,
    )


class ServerChecks(unittest.IsolatedAsyncioTestCase):
    async def test_valid_demo_control(self):
        async with serve(Model(CONFIG)) as url:
            result = await cli(url)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertTrue(json.loads(result.stdout)["ok"])

    async def test_wrong_running_adapter(self):
        async with serve(Model(CONFIG), "another_policy") as url:
            result = await cli(url)
        self.assertIn("WRONG_ADAPTER", [c["code"] for c in json.loads(result.stdout)["checks"]])

    async def test_reject_late_nan(self):
        class BadLater(Model):
            def get_action(self):
                chunk = super().get_action()
                if self.inferences in (2, 3):
                    chunk[0]["left_arm_joint_state"][0] = np.nan
                return chunk

        async with serve(BadLater(CONFIG)) as url:
            result = await cli(url)
        report = json.loads(result.stdout)
        self.assertIn("ACTION_NOT_FINITE", [c["code"] for c in report["checks"]],
                      f"exit {result.returncode}, {report['summary']}")
        self.assertFalse(report["ok"])

    async def test_unknown_robot_json(self):
        with TemporaryDirectory() as folder:
            manifest = yaml.safe_load((DEMO / "moravec-policy.yaml").read_text())
            manifest["interface"]["robot"] = "yamm"
            manifest["serve"]["command"] = ["python", "serve.py"]
            path = Path(folder) / "moravec-policy.yaml"
            path.write_text(yaml.safe_dump(manifest))
            async with serve(Model(CONFIG)) as url:
                result = await cli(url, path)
        self.assertTrue(result.stdout, result.stderr)
        self.assertIn("UNKNOWN_ROBOT", [c["code"] for c in json.loads(result.stdout)["checks"]])

    async def test_two_trials_do_not_share_latest_observation(self):
        class Echo:
            def update_obs(self, obs):
                self.value = obs["instruction"]

            def get_action(self):
                return self.value

        def run(url):
            def client(name):
                return WsModelClient(url=url, evaluation_id=name, trial_id=name,
                                     request_timeout_s=3, max_connect_attempts=1)
            with client("A") as first, client("B") as second:
                first.call("update_obs", obs={"instruction": "A"})
                with self.assertRaisesRegex(WsError, "Another client"):
                    second.call("update_obs", obs={"instruction": "B"})
                with self.assertRaisesRegex(WsError, "Another client"):
                    second.call("reset")
                self.assertEqual(first.call("get_action"), "A")

        async with serve(Echo()) as url:
            await asyncio.to_thread(run, url)


    async def test_handoff_resets_before_prepare_and_failed_reset_blocks_calls(self):
        class Faulty(Model):
            fail = False

            def reset(self):
                if self.fail:
                    raise ValueError("reset failed")
                super().reset()

        model = Faulty(CONFIG)

        def exercise(url):
            def client(name):
                return WsModelClient(url=url, evaluation_id=name, trial_id=name, action_case_id="case")
            with client("A") as first:
                first.call("get_action")
            with client("B") as second:
                second.call("prepare_case")
                self.assertEqual(second.call("get_action")[0]["debug"]["inference"], 1)
                model.fail = True
                with self.assertRaisesRegex(WsError, "reset failed"):
                    second.call("reset")
                with self.assertRaisesRegex(WsError, "Reset the model"):
                    second.call("get_action")
                model.fail = False
                second.call("reset")

        with self.assertLogs("client_server.model_server", level="ERROR"):
            async with serve(model) as url:
                await asyncio.to_thread(exercise, url)

    async def test_reconnect_preserves_session_and_replay(self):
        from client_server.protocol.messages import MessageType

        async with serve(Model(CONFIG)) as url:
            client = PolicyEvalClient(PolicyEvalClientConfig(url=url, evaluation_id="resume"))
            try:
                await client.connect()
                async def infer(key):
                    frame = await client.request(MessageType.CALL, {"func_name": "get_action"}, _request_id=key)
                    return frame.payload["result"][0]["debug"]["inference"]
                self.assertEqual(await infer("original"), 1)
                await client._reset_connection_state()
                await client.connect()
                self.assertEqual(await infer("original"), 1)
                self.assertEqual(await infer("next"), 2)
            finally:
                await client.close()


class StarterChecks(unittest.TestCase):
    def test_guide_manifest_schema(self):
        example = (ROOT / "INTEGRATION.md").read_text().split("```yaml\n", 1)[1].split("```", 1)[0]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "moravec-policy.yaml"
            path.write_text(example)
            report = validate.Report(str(path))
            validate.load_manifest(path, report)
            self.assertTrue(report.ok, report.checks)

    def test_new_adapter_and_stale_launch_commands(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            template = root / "policy/demo_policy"
            template.mkdir(parents=True)
            for name in ("__init__.py", "model.py", "deploy.py", "deploy.yml", "Dockerfile", "moravec-policy.yaml"):
                shutil.copyfile(DEMO / name, template / name)
            custom = create_policy(root, "my_policy")
            self.assertTrue(validate.validate(custom).ok)
            with self.assertRaises(FileExistsError):
                create_policy(root, "my_policy")
            for name in ("deploy.yml", "Dockerfile", "moravec-policy.yaml"):
                with self.subTest(stale=name):
                    file = custom / name
                    original = file.read_text()
                    shutil.copyfile(template / name, file)
                    self.assertIn("ADAPTER_CONFIG", [c.code for c in validate.validate(custom).checks])
                    file.write_text(original)
            (custom / "deploy.yml").write_text("")
            self.assertIn("ADAPTER_CONFIG", [c.code for c in validate.validate(custom).checks])

    def test_ee_roundtrip(self):
        for name in ("yam", "arx_x5"):
            robot = get_robot_action_dim_info(name)
            obs = validate.synthetic_observation({"cameras": {}}, robot)
            for op in ("pack", "unpack"):
                with self.subTest(robot=name, operation=op):
                    if op == "pack":
                        self.assertEqual(pack_robot_state(obs, "ee", robot).shape, (16,))
                    else:
                        action = unpack_robot_state(np.zeros(16), "ee", robot)
                        self.assertEqual(action["left_ee_pose"].shape, (7,))

    def test_astra_mixed_horizons(self):
        class Stub:
            def __init__(self):
                self.steps = []

            def get_running_env_idx_list(self):
                return [0, 1]

            def get_obs_batch(self, ids):
                return [{"env_idx": i} for i in ids]

            def take_action_batch(self, actions, ids):
                self.steps.append(actions)

            def is_episode_end(self):
                return len(self.steps) >= 3

            def call(self, func_name, obs=None):
                if func_name == "get_action_batch":
                    if obs == [0, 1]:
                        return [["a1", "a2", "a3"], ["b1"]]
                    if obs == [1]:
                        return [["b2", "b3"]]
                    raise AssertionError(obs)

        stub = Stub()
        eval_one_episode_batch(stub, stub)
        self.assertEqual(stub.steps, [["a1", "b1"], ["a2", "b2"], ["a3", "b3"]])

    def test_noncontiguous_env_ids_survive_batch_shrink(self):
        from unittest.mock import Mock
        env = Mock()
        env.get_running_env_idx_list.side_effect = [[0, 4], [4], [4]]
        env.is_episode_end.side_effect = [False, False, False, True]
        env.get_obs_batch.side_effect = lambda ids: [{} for _ in ids]
        model = Model(CONFIG)

        def call(func_name, obs=None):
            method = getattr(model, func_name)
            return method() if obs is None else method(obs)

        eval_one_episode_batch(env, Mock(call=call))
        self.assertEqual(model.env_indices, [4])
        self.assertEqual(env.take_action_batch.call_count, 3)

    def test_airborne_block_is_not_a_success(self):
        sys.path.insert(0, str(ROOT / "examples/yam_mujoco"))
        try:
            import mujoco
            import yam_scene
        except ImportError as exc:
            self.skipTest(str(exc))
        finally:
            sys.path.pop(0)
        if not yam_scene.STATION.exists():
            self.skipTest("Requires the pinned i2rt station model")
        with patch.object(mujoco, "Renderer", return_value=None):
            env = yam_scene.YamTabletop()
        joint = env.data.joint("block_free")
        joint.qpos[:3] = [*yam_scene.PLATE_POS[:2], 0.045]
        joint.qvel[0] = 1.5
        mujoco.mj_forward(env.model, env.data)
        initial = env.block_on_plate()
        for _ in range(50):
            mujoco.mj_step(env.model, env.data)
        self.assertEqual((initial, env.block_on_plate()), (False, False))
        env.reset()
        joint.qpos[:3] = [*yam_scene.PLATE_POS[:2], 0.027]
        hold = {f"{arm}_{key}": value for arm in yam_scene.ARMS
                for key, value in (("arm_joint_state", np.zeros(6)), ("ee_joint_state", [1]))}
        env.step(hold)
        self.assertFalse(env.block_on_plate())
        for _ in range(20):
            env.step(hold)
        self.assertTrue(env.block_on_plate())
        env.reset()
        self.assertFalse(env.block_on_plate())


if __name__ == "__main__":
    unittest.main()
