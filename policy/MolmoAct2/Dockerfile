# syntax=docker/dockerfile:1
# MolmoAct2-BimanualYAM with its weights inside: no network needed at run time.
# Linux x86_64 with an NVIDIA GPU. Downloads 21.8 GB. Build from the repository root:
#   docker build --platform linux/amd64 -f policy/MolmoAct2/Dockerfile -t molmoact2:local .
ARG PYTHON_IMAGE=python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

# The checkpoint, including its model code. Each file is checked against weights.sha256.
FROM ${PYTHON_IMAGE} AS weights
COPY policy/MolmoAct2/weights.sha256 policy/MolmoAct2/fetch_weights.py /build/
RUN python /build/fetch_weights.py /build/weights.sha256 /opt/models/molmoact2-yam \
    --repo allenai/MolmoAct2-BimanualYAM --revision 8dcbed66f2380e4393189c303ea72488eb9e63c2 --files 20 --bytes 21781414659

FROM ${PYTHON_IMAGE}
# transformers copies the checkpoint's model code into HF_HOME, so that must be on /tmp.
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface HOME=/tmp NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY policy/MolmoAct2/requirements.lock /tmp/requirements.lock
RUN python -m pip install --upgrade pip==25.3 \
    && python -m pip install --require-hashes -r /tmp/requirements.lock
COPY --from=weights /opt/models /opt/models
COPY policy/MolmoAct2/NOTICE /opt/models/NOTICE
WORKDIR /app
COPY . /app
RUN python -m pip install --no-deps --no-build-isolation -e /app \
    && python -c "from moravec_policy.policy.MolmoAct2.model import Model"
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/MolmoAct2/deploy.yml", "--host", "0.0.0.0"]
