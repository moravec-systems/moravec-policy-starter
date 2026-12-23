# Moravec policy starter

Working examples of robot policies and controllers for Moravec, a simulator to try them in, and a tool that tells you whether your container will run on a Moravec station before you upload it.

```
 your container                                        station
 ──────────────                                        ───────
 update_obs(cameras, joint state, instruction)  ◄───   sees the robot
 get_action() → the next few joint targets      ───►   controller → robot or simulator
```

You write one Python class. The station owns the robot, the cameras, the controller, the scoring and the recording. The same container runs in simulation and on a real robot.

## Start

```sh
git clone https://github.com/moravec-systems/moravec-policy-starter && cd moravec-policy-starter
uv venv && uv pip install -e '.[sim]' && source .venv/bin/activate
python sim/fetch_models.py                                  # robot models, about 150 MB, once
python sim/run.py policy/small_franka --episodes 5          # videos in results/small_franka
```

That is a small trained model putting a block on a plate with a Franka arm. It needs no GPU.

## Examples

| Folder | What it shows | Robot | Needs |
| --- | --- | --- | --- |
| [small_franka](policy/small_franka) | A small model you can train in minutes. **Start here.** | Franka | CPU |
| [Pi_05](policy/Pi_05) | Physical Intelligence π0.5 | Franka | GPU |
| [GR00T_N17](policy/GR00T_N17) | NVIDIA GR00T N1.7 | Franka | GPU |
| [MolmoAct2](policy/MolmoAct2) | Ai2 MolmoAct2, two arms | Two YAMs | GPU |
| [llm_agent](policy/llm_agent), [llm_agent_yam](policy/llm_agent_yam) | A hosted language model moves the arm by itself | Franka, two YAMs | CPU, a model API |
| [planner](policy/planner) | A hosted language model picks the step, `small_franka` moves | Franka | CPU, a model API |
| [smooth_joint_position](controllers/smooth_joint_position) | Your own controller, in C++ | Franka | |

[demo_policy](policy/demo_policy) returns zeros. It is the template for a new policy, not something to run on a robot.

The Franka here has a Robotiq 2F-85 gripper, the DROID setup. Every folder has a `model.py` (the class), a `deploy.yml` (its settings), a `Dockerfile` and a `moravec-policy.yaml` (what the station needs to know).

**Where the model runs is up to you.**

- **In the container.** Weights go in the image. This is the usual case.
- **A hosted model.** Declare `model_access` in the manifest. The container still has no network: the station passes its chat requests to the model and keeps the key.
- **On your own server.** `sim/run.py --url` and `moravec-validate --url` work with a server anywhere, with a token. Hosted evaluations do not connect to a URL yet, so submit a container.

## Will my container run?

```sh
docker build --platform linux/amd64 -f policy/small_franka/Dockerfile -t small-franka:local .
moravec-validate policy/small_franka --run --image small-franka:local
```

This starts the image the way a station does (no network, read-only disk, no root), runs two short episodes with made-up observations, and checks every reply. A good image ends with:

```
  PASS  run.station: no network, read-only disk, user 10001:10001
  PASS  serve.ready: the server answered after 6 s
  PASS  contract.actions: 8 actions of arm_joint_state, ee_joint_state
  PASS  contract.episodes: 4 chunks over two episodes, all valid
This image runs under station restrictions.
```

A bad one names the cause and the fix:

```
  FAIL  serve.ready: the container exited with code 1 before serving: … Read-only file system: '/app/cache'
        WRITES_TO_IMAGE: The disk is read-only. Write under /tmp, or declare a VOLUME for a cache.
```

A policy with `model_access` also needs `--model <id> --model-url <base URL>`, with your key in `MODEL_API_KEY`. [All the rules and error codes](INTEGRATION.md#check-your-container) are in the integration guide. The check cannot tell whether your GPU matches the station's, or whether the policy is any good.

## Try it in simulation

```sh
python sim/run.py policy/small_franka                                       # server on this machine
python sim/run.py policy/small_franka --image small-franka:local            # the image, as a station runs it
python sim/run.py policy/small_franka --url wss://policy.example.com        # your own server
python sim/run.py policy/small_franka --controller controllers/smooth_joint_position
```

The simulator is MuJoCo with one task, a block and a plate, on a Franka or two YAMs. The robot's joints, cameras, rates and call order match a Moravec station; the scene and its looks do not. Use it to find mistakes, not to measure a policy. It waits for every reply, so a slow model or network does not change the result. On a real robot it does.

## Write your own

```sh
python scripts/new_policy.py my_policy     # copies demo_policy and renames everything
```

Edit `model.py`, fix the `interface` in `moravec-policy.yaml`, build, and check. Then push the image, put its digest in the manifest and run `moravec-validate policy/my_policy --submit`. The [integration guide](INTEGRATION.md) has the observation and action format.

## Robots

| `robot` | Setup | Arm joints | Rate | Cameras |
| --- | --- | --- | --- | --- |
| `droid` | Franka Panda, Robotiq 2F-85 | 7 | 15 Hz | `wrist`, `exterior_1`, `exterior_2` |
| `yam_bimanual` | Two I2RT YAM arms, linear grippers | 6 + 6 | 25 Hz | `overhead`, `overview`, `left_wrist`, `right_wrist` |
| `yam` | One I2RT YAM arm, linear gripper | 6 | 25 Hz | `overhead`, `overview`, `wrist` |
| `ur5e_robotiq_2f_85` | UR5e, Robotiq 2F-85 | 6 | 15 Hz | `wrist`, `exterior_1`, `exterior_2` |
| `ur10e_robotiq_2f_85` | UR10e, Robotiq 2F-85 | 6 | 15 Hz | `wrist`, `exterior_1`, `exterior_2` |

Joint limits, home pose and frames are in [`_robot_info.json`](utils/robot/_robot_info.json). The simulator covers the first two.

## Tests

```sh
python -m unittest discover -s tests                            # rules, server, simulator
MORAVEC_CONTAINER_TESTS=1 python -m unittest tests.test_containers -v   # 19 good and broken images, about 5 minutes
```

Licensed under [Apache 2.0](LICENSE). Sources and their licences are in [THIRD_PARTY.md](THIRD_PARTY.md).
