# GR00T_N17

NVIDIA's GR00T N1.7 for the Franka DROID setup, with the public [GR00T-N1.7-DROID](https://huggingface.co/nvidia/GR00T-N1.7-DROID) weights and [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) at a pinned commit. It predicts 40 steps and returns the first 8.

GR00T also loads NVIDIA's Cosmos-Reason2-2B. Accept its terms on [Hugging Face](https://huggingface.co/nvidia/Cosmos-Reason2-2B) first, and have a token ready. Then, on a Linux machine with an NVIDIA GPU of 24 GB:

```sh
export HF_TOKEN=...
docker build --platform linux/amd64 --secret id=HF_TOKEN,env=HF_TOKEN -f policy/GR00T_N17/Dockerfile -t gr00t:local .
moravec-validate policy/GR00T_N17 --run --image gr00t:local
```

The token is used for the download and is not stored in the image.

> This example has not been run end to end yet: the image was not built with its weights.

**For your own fine-tune**, put the checkpoint in the image and set `model_path` and `embodiment_tag` in `deploy.yml`. `model.py` converts the station's state to the DROID layout, so another embodiment needs changes there.
