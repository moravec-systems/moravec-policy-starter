# Integration guide

- [The policy class](#the-policy-class)
- [Observations and actions](#observations-and-actions)
- [Submitting a policy](#submitting-a-policy)
- [What a station gives your container](#what-a-station-gives-your-container)
- [Check your container](#check-your-container)
- [Calling a hosted model](#calling-a-hosted-model)
- [Running on your own server](#running-on-your-own-server)
- [Your own controller](#your-own-controller)
- [Without this repository: the protocol](#without-this-repository-the-protocol)

## The policy class

```python
class Model:
    def __init__(self, config): ...     # config is deploy.yml; load the weights here
    def reset(self): ...                # a new episode starts
    def update_obs(self, obs): ...      # the newest observation
    def get_action(self): ...           # return the next few actions, oldest first
```

`python scripts/new_policy.py my_policy` makes a folder with this class, a Dockerfile, `deploy.yml` and a manifest that agree with each other. To serve a class from your own code, skip the folder and call:

```python
from client_server.model_server import serve_model

serve_model(MyPolicy(), host="0.0.0.0", port=6000)
```

A station calls, for every episode: `reset`, then `update_obs` and `get_action`, then `update_obs` once per control step while the actions run, then `update_obs` and `get_action` again. One container serves every episode of an evaluation, so `reset` must clear everything.

## Observations and actions

```python
obs = {
    "instruction": "Put the red block on the green plate.",
    "vision": {"wrist": {"color": <uint8 (height, width, 3) RGB>}, ...},   # the cameras your manifest names
    "state": {
        "arm_joint_state": <7 joint angles, radians>,
        "ee_joint_state": <1 gripper opening, 0 closed to 1 open>,
        "ee_pose": <x, y, z, qw, qx, qy, qz of the flange in the arm's base frame, metres>,
    },
}

# action_type: joint
[{"arm_joint_state": <7 absolute joint angles>, "ee_joint_state": <1 gripper opening>}, ...]
# action_type: ee
[{"ee_pose": <7 numbers, as above>, "ee_joint_state": <1 gripper opening>}, ...]
```

- **Two arms** use the same names with `left_` and `right_` in front: `left_arm_joint_state`, `right_ee_pose`.
- **Actions are absolute targets**, one per control step at the robot's rate. If your model predicts deltas, add them to the state first.
- **Return exactly these keys.** A station ends the episode if an action has any other key, a wrong size, or a NaN.
- **The fingertips** are not at `ee_pose`. The offset from the flange to the point between the fingertips is `ee_tcp_offset` in [`_robot_info.json`](utils/robot/_robot_info.json): 0.1628 m along z for the Franka with the Robotiq gripper.
- **More state** is available if you list it under `state_fields`: `ee_tcp_offset`, `ee_joint_target` (last commanded opening), `arm_joint_position_limits`.

## Submitting a policy

You send an image pinned by digest and a manifest, `moravec-policy.yaml`, that says how to start it:

```yaml
schema: moravec.policy/v1
name: my-policy
version: "1.0.0"                     # your version or checkpoint label
image: registry.example.com/team/my-policy@sha256:<digest>
checkpoint: /app/policy/my_policy/weights.pt   # where the weights are in the image, or null
serve:
  command: [python, setup_policy_server.py, --config_path, policy/my_policy/deploy.yml, --host, 0.0.0.0]
  port: 6000
  startup_timeout_s: 600             # time to load the model and open the port
resources:
  gpu_count: 1
  min_gpu_memory_gb: 24
interface:
  robot: droid                       # from the table in README.md
  action_type: joint                 # joint or ee
  cameras:                           # names from the table, at the size you want
    wrist: [180, 320, 3]
    exterior_1: [180, 320, 3]
  chunk_steps: 15                    # actions per get_action call, or variable
  batching: false                    # whether update_obs_batch and get_action_batch exist
```

The full format is in [`schemas/moravec-policy.v1.json`](schemas/moravec-policy.v1.json). Stations do not accept `secrets` or `format: native`, though the schema still has them. Put weights in the image, and convert to the standard format in `model.py`.

Push the image, set its digest, and run `moravec-validate policy/my_policy --submit`. It tests exactly the image you are submitting.

## What a station gives your container

| | |
| --- | --- |
| Platform | linux/amd64 |
| Network | None. No internet, no DNS. Weights and tokenizers must be in the image. |
| Disk | Read-only, except `/tmp` (4 GB, counted as memory) and any `VOLUME` the image declares, which is kept between runs |
| User | Never root. A numeric `USER` is kept; a name, `root` or nothing becomes `65534:65534` with `HOME=/tmp` |
| Memory | 32 GB, no swap, 1024 processes |
| GPU compile caches | `/moravec-cache`, kept between runs, set for JAX, PyTorch, Triton and CUDA |
| Python | `python3` or `python` must be on `PATH`. The station uses it to reach your server, whatever language that is in |
| Time | `startup_timeout_s` to open the port, 120 s for each call (780 s with `model_access`) |

Make files readable by any user (`chmod -R a+rX`), and a `VOLUME` writable by any user.

## Check your container

```sh
moravec-validate policy/my_policy                                  # manifest and files
moravec-validate policy/my_policy --run --image my-policy:local    # start the image as a station does
moravec-validate policy/my_policy --url wss://policy.example.com   # a server that is already running
```

Add `--json` for a report your CI can read. It exits with 1 if anything fails. Only `--run` and `--submit` test the station's restrictions, and custom `--docker-arg` options turn them off.

| Code | What to do |
| --- | --- |
| `WRITES_TO_IMAGE` | Write under `/tmp`, or declare a `VOLUME` |
| `NEEDS_NETWORK` | Something downloads at run time. Put it in the image |
| `NOT_READABLE` | The files need `chmod -R a+rX` |
| `SERVER_EXITED`, `SERVER_NOT_READY` | It crashed, or never opened `serve.port`. The output is in the report |
| `OUT_OF_MEMORY` | Over 32 GB of memory, or the GPU's |
| `NO_PYTHON` | Install Python in the image |
| `IMAGE_PLATFORM` | Build with `--platform linux/amd64` |
| `ACTION_KEYS`, `ACTION_SHAPE`, `ACTION_CHUNK_LENGTH`, `ACTION_NOT_FINITE` | The reply does not match `interface` |
| `REPLY_REFUSED` | Over 1 MiB, not MessagePack, or text or objects inside an array |
| `POLICY_CALL_FAILED` | Your code raised an error. If it is on the second episode, look at `reset` |
| `POLICY_GAVE_UP` | A language model stopped because the check's pictures are only drawings. Use `sim/run.py --image` to finish the check |
| `UNKNOWN_ROBOT`, `UNKNOWN_CAMERA` | Use the names in the README's table |
| `MODEL_CALL_FAILED` | The hosted model, or the station's relay, refused a request |

What it cannot check: whether the model fits the station's GPU, how fast it runs there, and whether it does the task. Docker on a Mac has no GPU, so check a GPU image on a Linux machine that has one.

## Calling a hosted model

Declare it in the manifest:

```yaml
model_access:
  api: openai_chat_completions
```

Your container still has no network. The station sets `MORAVEC_MODEL_BASE_URL`, `MORAVEC_MODEL` and `MORAVEC_MODEL_API_KEY` (a placeholder), and relays chat completions to the model chosen for the evaluation. Any OpenAI client works. The relay:

- accepts `POST /v1/chat/completions` and `GET /v1/models`, up to 4 MiB a request, and only while an episode runs;
- refuses streaming, images by URL (send base64) and any tool that is not a function;
- limits calls per episode (`MORAVEC_MODEL_MAX_CALLS_PER_EPISODE`). `sim/run.py --max-model-calls` sets it locally.

Use `tool_choice="auto"`. Recent Claude models refuse `"required"`.

To test it, give the check or the simulator a model. The key stays on your machine:

```sh
export MODEL_API_KEY=...
moravec-validate policy/planner --run --image planner:local --model anthropic/claude-opus-5.5 --model-url https://openrouter.ai/api/v1
```

## Running on your own server

Set a token and start the server. Without the right token it answers 401:

```sh
export MORAVEC_POLICY_TOKEN=$(openssl rand -hex 32)
python setup_policy_server.py --config_path policy/small_franka/deploy.yml --host 0.0.0.0
```

The server speaks plain `ws://`. Put it behind something that adds TLS (a cloud load balancer, Caddy, a tunnel): the clients here refuse to send a token over an unencrypted connection. Then, with the same token set:

```sh
moravec-validate policy/small_franka --url wss://policy.example.com
python sim/run.py policy/small_franka --url wss://policy.example.com
```

One server holds one episode at a time. Hosted evaluations do not connect to a URL yet, so submit a container.

## Your own controller

Without one, the station's own controller follows your actions inside the robot's limits. To replace it, start from [`controllers/smooth_joint_position`](controllers/smooth_joint_position), a C++ library with five functions, and try it with `sim/run.py --controller`. A controller is uploaded separately from the policy, so any policy for that robot can use it.

The simulator runs controllers that command joint positions. It does not run torque controllers.

## Without this repository: the protocol

Any language can serve a policy. It is WebSocket with one binary MessagePack message per request and exactly one reply to each. Arrays use the [msgpack-numpy](https://github.com/lebedov/msgpack-numpy) format.

```python
{"message_type": "call", "message_id": "…", "evaluation_id": "…", "action_case_id": None, "trial_id": "…",
 "repeat_index": None, "step": 0, "sent_at": "…", "payload": {"func_name": "get_action"}}
```

| Request | `payload` | Reply |
| --- | --- | --- |
| `hello` | `{}` | `hello_ack`, with an optional `policy_name` |
| `reset` | `{"trial_id": …}` | `reset_result` |
| `call` | `{"func_name": "update_obs", "obs": …}` | `call_result` |
| `call` | `{"func_name": "get_action"}` | `call_result`, with the actions in `payload["result"]` |
| `trial_end` | `{"trial_id": …, "success": …, "outcome": …}` | `trial_end_ack` |

Copy the request's `message_id` into the reply. Send errors as `message_type: "error"` with a `code` and a `message` in the payload. [`station_client.py`](client_server/station_client.py) is a complete client in 150 lines, as strict as the station's.
