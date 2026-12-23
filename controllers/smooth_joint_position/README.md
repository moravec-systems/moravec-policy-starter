# smooth_joint_position

A small, tested example of your own robot controller for Moravec evaluations: a C++ controller that implements the `moravec.controller/v1` ABI, its manifest, a host test harness, and the scripts to build the Linux library that stations load.

## What a controller is

A controller sits between a policy and the robot. The policy sends action chunks a few times a second; the controller runs inside the station's real-time loop at the control rate and turns the latest chunk into the joint and gripper commands the arm follows, within safety limits.

```
 policy                       controller (this example)              robot or simulator
 ──────                       ──────────────────────                 ──────────────────
 action chunks, a few/s   ──► mv_update(), every step at rate_hz ──► joint position drives
 rows of joint positions,     interpolate · clamp · limit speed        + gripper
 velocities or EE poses
                          ◄── measured joint state, every step ───
```

Evaluations use Moravec's built-in default controller unless you choose a custom one. The default accepts joint position, joint velocity, end-effector pose and end-effector delta chunks, and solves inverse kinematics for Franka-based arms. Write your own when you want different tracking, smoothing or safety behaviour.

A controller is a shared library, never Python, so the same build runs on simulated and real stations. It runs in its own process: if it overruns its time budget, returns an error or crashes, the station switches the arm to the default controller, holds it and marks the episode faulted.

## Quickstart

You need CMake 3.20+, a C++17 compiler and Python 3. Docker is optional (to build the station library from macOS or ARM).

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure

python3 -m pip install jsonschema pyyaml
python3 scripts/validate_manifest.py
```

The tests load the built library the way the station does (`dlopen`) and drive it with a fake 7-joint arm at 1 kHz. They run on macOS and Linux.

See it move a robot in simulation, under any policy that returns joint positions (run from the repository root):

```sh
python sim/run.py policy/small_franka --controller controllers/smooth_joint_position
```

Then build the station library and push it with the [Moravec CLI](https://www.npmjs.com/package/moravec):

```sh
npm install -g moravec
moravec login

moravec controller build      # on Linux x86_64
scripts/build-linux.sh        # anywhere else, with Docker

moravec controller push       # uploads build/libsmooth_joint_position.so and registers a version
moravec controller list
```

Stations load **Linux x86_64** shared libraries only; `moravec controller push` refuses anything else, such as the macOS library the tests use. `scripts/build-linux.sh` builds and tests in an Ubuntu 22.04 container (`--platform linux/amd64`) and copies the result to `build/`.

To use it, start an evaluation in the console and choose your controller under **Advanced → Controller** (the list shows controllers for the policy's robot). `controller push` also prints the controller id for evaluation specs.

## The ABI in brief

The station calls five functions, defined in [`moravec_controller.h`](third_party/moravec/include/moravec_controller.h):

| Function | When | Rules |
| --- | --- | --- |
| `mv_configure(spec, params_yaml, &ctx)` | once, after loading | may allocate; reads joint limits, rate and command kind from `spec`, and the manifest's `params` |
| `mv_activate(ctx, state)` | start of every episode | |
| `mv_update(ctx, state, target, dt, out)` | every control step | real time: no allocation, locks, I/O, system calls or exceptions; finish within `budget_us` |
| `mv_deactivate(ctx)` | end of every episode | |
| `mv_cleanup(ctx)` | once, before unloading | free what `mv_configure` allocated |

Optional: `mv_abi_version` (export it, so the station can check the version), `mv_last_error` (shown in station logs), and `mv_debug_names` / `mv_debug_values` (up to 64 named numbers recorded every step).

`target` is the latest chunk from the policy: `steps` rows of `dim` values, row *k* meant for time `start_time + k * step_dt`, plus a `revision` that increments with every new chunk. Kind `MV_TARGET_NONE` means no chunk has arrived yet this episode. Every row ends with one value per gripper (0 open, 1 closed). Units are SI and radians; arrays follow the station's joint order.

`out` receives one value per joint, meaning whatever the manifest's `command` says: `joint_position` or `joint_velocity` (L3), or `joint_effort` (L4, torque).

## This example

`src/smooth_joint_position.cpp` (under 300 lines, a third of them comments) commands joint positions from `joint_position` chunks:

1. **Interpolate.** Evaluates the chunk at the end of the coming step, linearly between rows.
2. **Hold.** Holds the activation pose until the first chunk arrives, tracks row 0 before a chunk starts, and holds the last row after it ends until a new chunk replaces it.
3. **Clamp.** Rejects NaN or infinite targets with an error; keeps each joint `position_margin` inside its limits; moves each joint at most `velocity_scale * velocity_max * dt` per step, so a jump in the target becomes a ramp; keeps grippers in 0..1.

| Param | Default | Meaning |
| --- | --- | --- |
| `velocity_scale` | 0.5 | fraction of each joint's velocity limit, in (0, 1] |
| `position_margin` | 0.02 | radians kept clear of each joint limit |

Debug values recorded every step: `target.row` (chunk row tracked, with fraction) and `clamped_joints` (joints a limit changed).

| File | What |
| --- | --- |
| `src/smooth_joint_position.cpp` | The controller |
| `moravec-controller.yaml` | Its manifest: DROID arm, `joint_position` in and out, 1 kHz, 200 µs budget |
| `CMakeLists.txt` | Builds `build/libsmooth_joint_position.so`; honours `-DMORAVEC_CONTROLLER_INCLUDE_DIR` from `moravec controller build` |
| `tests/` | Behaviour tests with a fake station, ABI checks, and a check that only `mv_*` symbols are exported |
| `scripts/` | Manifest validation, Linux build in Docker |
| `third_party/moravec/` | The ABI headers; `schemas/` holds the manifest schema |

## Adapting it

- **Rename.** Change `name` and `library` in `moravec-controller.yaml` and the target name in `CMakeLists.txt` and `tests/CMakeLists.txt`.
- **Another robot.** Set `embodiment` to the robot's id. The code reads joint and gripper counts and limits from `mv_spec`, so it is not tied to one arm.
- **More action kinds.** Add the kind to `accepts`, then handle it in `mv_update`. `joint_velocity` rows can be integrated from the last command; `ee_pose` and `ee_delta` need your own inverse kinematics.
- **Different control.** Change `command` and what you write to `out->values`. A torque (`joint_effort`, L4) controller computes, for example, `tau = K (q_d - q) + D (qd_d - qd)` and clamps it to `spec->effort_max`; it needs stations that run L4 controllers.
- **Params.** `moravec_params.hpp` reads the manifest's `params` in `mv_configure` (`params.number`, `params.numbers`, `params.boolean`, `params.string`). Validate them there and fail with a clear `mv_last_error`.
- **Stay real time.** Allocate every buffer in `mv_configure`, keep `mv_update` free of allocation, locks and I/O, and set `budget_us` above your measured worst case. Extend `tests/controller_test.cpp` as you go.

## Limits

- Stations load Linux x86_64 shared libraries; macOS builds are for the tests only. The Docker build needs glibc 2.34 or newer on the station; on Linux the library links the C++ runtime statically and depends only on libc.
- `rate_hz` is at most 4000; an `mv_update` that exceeds `budget_us` faults the episode.
- One manifest describes one controller for one embodiment.
- `moravec_params.hpp` reads the YAML that the manifest's `params` produce (mappings, lists, numbers, booleans, strings); anchors, tags and multi-line strings are rejected.
- The schema also allows ONNX controllers (`model:` instead of `library:`); stations do not run them yet.

## License

Apache License 2.0, see [LICENSE](../../LICENSE). The vendored ABI headers and schema are described in [THIRD_PARTY.md](THIRD_PARTY.md).
