# small_franka

A small network (3.7 MB, no GPU) that puts a red block on a green plate with a Franka arm. It sees two camera pictures, the arm's state and the instruction, and returns the next 8 joint targets, about half a second. The weights are in the repository.

```sh
python sim/run.py policy/small_franka --episodes 20
```

It succeeds in 20 of 20 on starting positions it was not trained on. It has only ever seen this simulated scene, so expect nothing from it anywhere else.

As a container:

```sh
docker build --platform linux/amd64 -f policy/small_franka/Dockerfile -t small-franka:local .
moravec-validate policy/small_franka --run --image small-franka:local
python sim/run.py policy/small_franka --image small-franka:local
```

## Train it yourself

```sh
uv pip install torch==2.16.0
python policy/small_franka/training/collect.py               # 800 episodes from a scripted teacher, 1.9 GB
python policy/small_franka/training/train.py --device mps    # or cuda, cpu
```

Training took 7 minutes on an Apple GPU. The teacher ([`sim/expert.py`](../../sim/expert.py)) reads the block's position from the simulator. The network does not get it, and has to look.
