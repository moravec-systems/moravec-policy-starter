"""Download the pinned checkpoint and its backbone while the image builds.

The backbone, nvidia/Cosmos-Reason2-2B, is gated: accept its terms on Hugging Face, then pass a token
as a build secret (see README.md). The token is not stored in the image.
"""
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path("/weights")
CHECKPOINT = ("nvidia/GR00T-N1.7-DROID", "05e7cc97e40dbd33b0890c35cc0214fcb0547ab5", ROOT / "GR00T-N1.7-DROID")
# GR00T accepts a backbone only if its path contains nvidia/Cosmos-Reason2.
BACKBONE = ("nvidia/Cosmos-Reason2-2B", "9ce19a195e423419c349abfc86fd07178b230561", ROOT / "nvidia/Cosmos-Reason2-2B")

token = Path("/run/secrets/HF_TOKEN").read_text().strip()
for repo, revision, folder in (CHECKPOINT, BACKBONE):
    snapshot_download(repo, revision=revision, local_dir=folder, token=token)

# Point the checkpoint at the local backbone, so nothing is looked up at run time.
config = CHECKPOINT[2] / "config.json"
config.write_text(json.dumps({**json.loads(config.read_text()), "model_name": str(BACKBONE[2])}, indent=2))
processor = CHECKPOINT[2] / "processor_config.json"
data = json.loads(processor.read_text())
data.setdefault("processor_kwargs", {})["model_name"] = str(BACKBONE[2])
processor.write_text(json.dumps(data, indent=2))
