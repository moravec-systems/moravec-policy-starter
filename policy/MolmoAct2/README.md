# MolmoAct2

Ai2's MolmoAct2 for two YAM arms, with the public [MolmoAct2-BimanualYAM](https://huggingface.co/allenai/MolmoAct2-BimanualYAM) weights. It reads three cameras and returns 30 joint targets for both arms.

On a Linux machine with an NVIDIA GPU (checked with 48 GB):

```sh
docker build --platform linux/amd64 -f policy/MolmoAct2/Dockerfile -t molmoact2:local .     # downloads 21.8 GB
moravec-validate policy/MolmoAct2 --run --image molmoact2:local
python sim/run.py policy/MolmoAct2 --image molmoact2:local
```

The build puts the weights in the image and checks every file against [`weights.sha256`](weights.sha256). The checkpoint includes model code, which runs when it loads (`trust_remote_code`), so read it before you change the revision.

- The checkpoint was trained at 30 steps a second and hosted YAM stations run 25, so motions are a little slower than in its data.
- It was trained on real pictures and does poorly in this repository's plain simulated scene. Use that run to check the wiring.
- `actions_per_chunk` in `deploy.yml` sets how many of the 30 steps to return. Change `chunk_steps` in the manifest with it.
