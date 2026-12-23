# Pi_05

Physical Intelligence's π0.5 for the Franka DROID setup, with the public `pi05_droid_jointpos` weights and [openpi](https://github.com/Physical-Intelligence/openpi) at a pinned commit. It returns 15 joint targets, one second of motion.

On a Linux machine with an NVIDIA GPU (about 7 GB of its memory):

```sh
docker build --platform linux/amd64 -f policy/Pi_05/Dockerfile -t pi05:local .     # downloads 12.4 GB
moravec-validate policy/Pi_05 --run --image pi05:local
python sim/run.py policy/Pi_05 --image pi05:local
```

The build puts the weights in the image and checks every file against [`weights.sha256`](weights.sha256). The first action takes longer, because JAX compiles the model.

The model was trained on real pictures and does poorly in this repository's plain simulated scene. Use that run to check the wiring.

**For your own fine-tune**, put the checkpoint in the image and point `model_path` in `deploy.yml` at it. `model.py` assumes joint actions predicted as changes from the current state, and normalization statistics under `assets/droid`.

The weights derive from PaliGemma and come under the Gemma terms: see [`NOTICE`](NOTICE).
