# Policy integration

## Submitting a policy

Send Moravec two things:

1. **A container image pinned by digest** (`registry/repository@sha256:…`, linux/amd64) that starts the policy server on port 6000. Build it like the examples in `policy/<name>/Dockerfile`. The simplest package includes the model weights in the image, so one digest identifies everything that runs. Moravec pulls it from your registry using read-only access you grant separately; never put credentials in the image, the manifest, or Git.
2. **A manifest, `moravec-policy.yaml`**, describing how to start the image and what it expects. Each example folder has one.

**What a Moravec station gives your container.** Build the image for these conditions; the station enforces them:
- **No network.** Only loopback: no internet, no cloud APIs, nothing on the host. Put the weights in the image; a policy that downloads them at startup, or calls an API on every step, cannot run on a station.
- **A read-only filesystem.** Only `/tmp` is writable (`TMPDIR` points there), plus any directory the image declares as a `VOLUME`: a mounted cache directory that persists between runs.
- **Never root.** `USER` must be numeric and non-zero (`uid` or `uid:gid`, neither 0); anything else, including a user name or no `USER`, runs as `65534:65534` (nobody, with `HOME=/tmp`). So keep the image's files readable by that user, and create any `VOLUME` directory writable by it (`RUN mkdir -p /cache && chmod 1777 /cache`).

```yaml
schema: moravec.policy/v1
name: my-policy                      # your name for the policy
version: "1.0.0"                     # your version or checkpoint label
image: registry.example.com/team/my-policy@sha256:<digest>
checkpoint: /app/checkpoints/my-checkpoint   # where the weights are inside the image
serve:
  command: [python, setup_policy_server.py, --config_path, policy/my_policy/deploy.yml, --host, 0.0.0.0]
  port: 6000
  startup_timeout_s: 600             # time to load the model and open the port
resources:
  gpu_count: 1
  min_gpu_memory_gb: 24
secrets: []                          # names of environment variables Moravec must provide, if any
interface:
  robot: yam                         # a robot in utils/robot/_robot_info.json
  action_type: joint                 # joint or ee
  cameras:
    top: [480, 640, 3]
    left: [480, 640, 3]
    right: [480, 640, 3]
  chunk_steps: 30                    # actions returned per get_action call
  batching: false                    # whether get_action_batch is supported
```

| Field | Meaning |
| --- | --- |
| `image` | Image reference pinned by `sha256` digest. A tag alone is not accepted. |
| `checkpoint` | Path of the weights inside the image. |
| `serve` | Command that starts the policy server, its port, and how long startup may take. |
| `resources` | GPUs and minimum GPU memory needed to load and run the model. |
| `secrets` | Names (never values) of environment variables the policy needs at run time, such as an API key. |
| `interface` | The observation and action format described below: robot, `joint` or `ee` actions, camera names, chunk length, and batching support. A policy with its own native format (like the GR00T example) sets `format: native` and describes its keys in `notes`. |

Before submitting, validate the policy with `moravec-validate`, installed by `pip install -e .`:

```sh
moravec-validate policy/my_policy                                # manifest and files only
moravec-validate policy/my_policy --run --image my-policy:local  # start the image with Docker and test it
moravec-validate policy/my_policy --url ws://127.0.0.1:6000      # or test a server you already started
```

The validator checks the [schema](schemas/moravec-policy.v1.json), scans for credentials, and verifies the starter's launch configuration. Fix static errors before testing a server. For standard policies it checks reset, every one of three synthetic inference calls, and both batch chunks when enabled. It checks keys, lengths, shapes, finite values, gripper range and quaternion norms. Native policies supply their own self-contained Python check script. Docker runs it inside the policy container. With `--url` the script runs on your machine, so use that option only for trusted native adapters. Use `--json` for a machine-readable report. These checks never execute actions on hardware.

- `--run` uses the station restrictions above, with fresh Docker volumes. The host connects to loopback through `docker exec`, which requires `python` in the image. No container port is published. Timing includes this transport.
- `--url` tests an existing server. Passing custom `--docker-arg` options to `--run` selects local development mode with a published loopback port and a warning. Both modes leave station compatibility unverified.
- After pushing the image, set the digest in the manifest and run `moravec-validate policy/my_policy --submit`. This runs the pinned image under station restrictions. URL, image and Docker overrides are rejected. Astra is marked `local_only: true` because it requires outbound API access.

### Offline station images

On a Linux amd64 GPU host with Docker BuildKit, follow the model README to download its pinned checkpoint to disk. Use the `station` build target to include it. Only pass directories containing the required model files, never home directories, credentials or a whole developer cache. Check redistribution terms before sharing an image.

For [MolmoAct2](policy/MolmoAct2/README.md#setup) on YAM, run from the repo root

```sh
docker buildx build --load --platform linux/amd64 --target station \
  --build-context checkpoint=policy/MolmoAct2/checkpoints/BimanualYAM \
  -f policy/MolmoAct2/Dockerfile -t molmoact2:station .
moravec-validate policy/MolmoAct2 --run --image molmoact2:station
```

For the other GPU examples, substitute the matching Dockerfile, policy directory and checkpoint context.

| Adapter | `checkpoint` context | Additional preparation |
| --- | --- | --- |
| Pi_05 | `policy/Pi_05/checkpoints/sim-10task/14077` | The build downloads the tokenizer into the image. |
| OpenWAM | `policy/OpenWAM/checkpoints/openwam-sim` | Include the full simulation snapshot and all required local backbones. |
| GR00T_N17 | `policy/GR00T_N17/checkpoints/libero_spatial` | Also pass `--build-context cosmos=/path/to/Cosmos-Reason2-2B` for an authorized local backbone snapshot. |

Keep the local development image separate. The default GPU build expects mounted weights and may download assets on first use. Always test the final image with a cold cache.

## Interface

Each `policy/<name>/model.py` exposes `Model(model_cfg)` with:

- `reset()`: clear episode state.
- `update_obs(obs)`: receive the current observation.
- `get_action()`: return an ordered list of action dictionaries.
- Optional `update_obs_batch(obs_list)` and `get_action_batch(env_idx_list=None)` for adapters that support batching.

Use one policy server per active evaluation. The first model request claims the server. Other clients can connect for health checks but their model calls are rejected until the owner disconnects. The bundled client keeps its session ID across reconnects so an interrupted request can replay. Start a new evaluation with `reset`. For batched evaluation the evaluator retains each environment's queued actions and requests new chunks only for environments whose queues have emptied.

Observations carry an instruction, named cameras under `vision`, and robot state under `state`. The demo roundtrip shows three RGB cameras and joint state. That is an example, not a universal model requirement: use the selected policy's documented camera and state mapping. Images are decoded at the server boundary by the existing image utilities. GR00T instead takes its checkpoint's native `video`, `state`, and `language` dictionaries; see its example for the LIBERO mapping.

For our bimanual joint examples, actions use `left_arm_joint_state`, `right_arm_joint_state`, `left_ee_joint_state`, and `right_ee_joint_state`. End-effector examples replace arm joint arrays with `left_ee_pose` and `right_ee_pose`; the demo uses `[x, y, z, qw, qx, qy, qz]`. A one-arm robot such as `droid` uses the same keys without the prefix: `arm_joint_state` or `ee_pose`, plus `ee_joint_state`. Grippers (`ee_joint_state`) run from 0 closed to 1 open. Moravec's DROID stations report `ee_pose` as the `panda_hand` frame (where the Robotiq gripper mounts) in the arm's base frame; the point between the fingertips is 0.1628 m further along its z axis. Coordinate frames and absolute/delta interpretation must agree with the checkpoint and evaluator. The evaluator executes action chunks and supplies subsequent observations.

## Debug values

A policy can attach intermediate values to a chunk, and Moravec records them in the episode's trace next to what the robot did: a value estimate, attention weights, a planner's subgoal, the number of diffusion steps. Put a `debug` dict on the **first** action of the chunk:

```python
chunk[0]["debug"] = {
    "value": 0.83,                      # a scalar
    "vla.attn": attn,                   # an array, e.g. float32 (heads, tokens)
    "subgoal": np.array([x, y, z]),     # one value for the whole chunk
    "row_value": per_row_values,        # or one per row: leading dimension = chunk length
}
```

- The map describes the whole chunk (one inference). For per-row data use a leading dimension equal to the number of actions.
- Names are lowercase words of `[a-z0-9_]`, optionally grouped with dots (`vla.attn`), at most 48 characters.
- Values are numbers or numeric arrays (booleans become 0/1), at most rank 4. A chunk carries at most 32 names, 4096 elements per value and 16384 in total.
- Only the first action may carry `debug`; any other key is still rejected. Debug values never change what the robot does, and omitting them changes nothing.
- A value whose shape differs from that name's first appearance in the episode, or that breaks the caps, is dropped and counted rather than failing the episode. `moravec-validate` reports the same rules as `ACTION_DEBUG` and `ACTION_DEBUG_STEP` failures.

The demo policy reports `inference` (calls since reset) and `action_norm` (one per action).

## Configuration

`deploy.yml` selects the policy, host, port, action type, environment configuration, and model-specific checkpoint settings. Install the core with `python -m pip install -e .`; follow the model README for its separate runtime and weights.

The installed Python namespace is `moravec_policy`; the checkout folder can have any name. Install it with `python -m pip install -e .` in each policy/evaluator environment. External evaluators should import `moravec_policy.policy.<name>.deploy`. `env_cfg_type` names a robot in `utils/robot/_robot_info.json`, which supplies its arm and gripper dimensions; add an entry there for a new robot.

WebSocket keepalive is off by default (`ws_ping_interval_s` and `ws_ping_timeout_s` are null). A policy server must not close a connection because keepalive pings went unanswered: the evaluator checks liveness with its own request timeouts, and a simulator can block for minutes (an Isaac stage build) without the connection being dead. Set both only for a long-lived link across a network you don't control.

## Remote serving

On the policy machine, with its runtime activated and checkpoint configured:

```sh
python setup_policy_server.py --config_path policy/GR00T_N17/deploy.yml \
  --overrides host=127.0.0.1 port=6000
```

For a quick remote test, tunnel the endpoint from the evaluator machine:

```sh
ssh -N -L 6000:127.0.0.1:6000 user@policy-host
```

The evaluator connects using the existing client:

```python
from client_server.model_client import WsModelClient

with WsModelClient(url="ws://127.0.0.1:6000",
                   evaluation_id="example", trial_id="trial-1") as client:
    client.call("reset")
    client.call("update_obs", obs=observation)  # supplied by the evaluator
    actions = client.call("get_action")
```

The checkpoint and evaluator configuration must already exist; this command does not provision them. The server has no built-in authentication/TLS, so the example binds loopback and uses SSH. A custom HTTP/gRPC provider requires a policy adapter. The LLM example (Astra) calls the OpenAI API from inside the policy server, so only that machine needs `OPENAI_API_KEY`.

## Quick validation

```sh
python scripts/demo_roundtrip.py
```

This starts a local WebSocket server. Two cases per registered robot (joint and end-effector) check action shapes, observation transport, batching, and reset for the registered robot dimensions. It uses synthetic images and the zero-action demo; it neither runs model inference nor establishes simulation or physical task success. Never send the demo's zero actions to physical hardware.

## Editing an adapter

Run `python scripts/new_policy.py my_policy`. This generates `policy/my_policy/` and updates the Dockerfile, manifest and deploy config together. If copying by hand, set `policy_name` to the folder name and update **both** launch commands to use `policy/my_policy/deploy.yml`. The generated model still produces synthetic actions until you replace it. Implement preprocessing, inference, and action conversion in `model.py`. Document required cameras, state, units, frames, checkpoint, and trained embodiment. The evaluator owns simulation, physical control, and scoring.

Use the Python server plus YAML as the primary serving entry point. Training and shell launch wrappers are not included. Each model README installs the model from its original repository at a pinned commit; clones land in ignored directories and weights are separate. Keep weights, credentials, and run outputs outside Git.

After upgrading an existing checkout, reinstall the editable package in each runtime.
