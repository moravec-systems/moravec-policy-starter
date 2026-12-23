# syntax=docker/dockerfile:1
# GR00T N1.7-DROID with its weights inside: no network needed at run time.
# Linux x86_64 with an NVIDIA GPU. Build from the repository root, with a Hugging Face token that has
# accepted the terms of nvidia/Cosmos-Reason2-2B. The token is used for the download and not stored:
#   docker build --platform linux/amd64 --secret id=HF_TOKEN,env=HF_TOKEN \
#     -f policy/GR00T_N17/Dockerfile -t gr00t:local .
FROM python:3.10.19-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    git libglib2.0-0 libgl1 libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY policy/GR00T_N17/requirements.lock /tmp/requirements.lock
RUN python -m pip install --upgrade pip==25.3 \
    && python -m pip install -r /tmp/requirements.lock
# NVIDIA's GR00T source, pinned. Dependencies are pinned above; training extras are not needed.
ARG GR00T_REVISION=23ace64f17aa5015259b8609d371eb61a357c776
RUN python -m pip install --no-deps "gr00t @ git+https://github.com/NVIDIA/Isaac-GR00T@${GR00T_REVISION}"
COPY policy/GR00T_N17/fetch_weights.py /build/
RUN --mount=type=secret,id=HF_TOKEN HF_HOME=/tmp/download python /build/fetch_weights.py \
    && rm -rf /tmp/download && chmod -R a+rX /weights
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/huggingface
COPY . /app
RUN python -m pip install --no-deps -e /app \
    && python -c "from moravec_policy.policy.GR00T_N17.model import Model"
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/GR00T_N17/deploy.yml", "--host", "0.0.0.0"]
