# Third-party notices

The shared client/server transport, model template, and data utilities include modified code from [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), revision `45ae74c1a427206f62d55f08f48f00295d2dc1a3`, under the [Apache License 2.0](LICENSE). Moravec modifications narrow the policies and robots, replace the documentation, remove branding and agent-tool configuration, change the Python namespace to `moravec_policy`, and add the validator, simulator and new examples. The GR00T, π0.5 and MolmoAct2 adapters (`model.py`) began from XPolicyLab's adapters for those models.

Model implementations are not distributed in this repository. Each Dockerfile installs the model from its original source at a pinned revision, and those sources retain their own licenses and notices:

| Example | Source | Revision |
| --- | --- | --- |
| GR00T_N17 | [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | `23ace64f17aa5015259b8609d371eb61a357c776` |
| Pi_05 | [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi) | `215abfb217dbac7d5f1273282331b9b1866c0479` |
| MolmoAct2 | [Ai2 MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM/tree/8dcbed66f2380e4393189c303ea72488eb9e63c2) | `8dcbed66f2380e4393189c303ea72488eb9e63c2` |

The MolmoAct2 adapter also follows Ai2's [YAM inference example](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/examples/yam/host_server_yam.py) and is narrowed to the official BimanualYAM checkpoint and its camera/state/action contract. Its snapshot includes executable model source loaded with `trust_remote_code=True`.

The simulator downloads robot models at pinned revisions; they are not distributed here: the Franka Panda and Robotiq 2F-85 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`0b8773ab17a2472e819ac366cd9f73d4df352435`) and the YAM arm from [i2rt](https://github.com/i2rt-robotics/i2rt) (`1276f63d640eb45c226efd3dc08430b810372e94`).

The headers and schema vendored in `controllers/smooth_joint_position` are described in [its own notices](controllers/smooth_joint_position/THIRD_PARTY.md).

Model weights have separate provider terms: the π0.5 weights derive from PaliGemma and come under the Gemma terms ([notice](policy/Pi_05/NOTICE)), MolmoAct2's are described in [its notice](policy/MolmoAct2/NOTICE), and GR00T's and Cosmos-Reason2's are on their model pages. An image you build contains those weights, so check their terms before you share it. The `small_franka` weights were trained by Moravec in this repository's simulator and are under this repository's license.
