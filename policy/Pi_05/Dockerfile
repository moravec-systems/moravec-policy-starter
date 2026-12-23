# syntax=docker/dockerfile:1
# π0.5-DROID with its weights inside: no network and no writable disk needed at run time.
# Linux x86_64 with an NVIDIA GPU. Downloads 12.4 GB. Build from the repository root:
#   docker build --platform linux/amd64 -f policy/Pi_05/Dockerfile -t pi05:local .
# openpi targets Python 3.11.
ARG PYTHON_IMAGE=python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

# The checkpoint and tokenizer. Each file is checked against weights.sha256.
FROM ${PYTHON_IMAGE} AS weights
COPY policy/Pi_05/weights.sha256 policy/Pi_05/fetch_weights.py /build/
RUN python /build/fetch_weights.py /build/weights.sha256 /opt/openpi-data --files 27 --bytes 12439400056

FROM ${PYTHON_IMAGE}
COPY --from=ghcr.io/astral-sh/uv:0.9.21@sha256:15f68a476b768083505fe1dbfcc998344d0135f0ca1b8465c4760b323904f05a /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" \
    OPENPI_DATA_HOME=/opt/openpi-data HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential linux-libc-dev git ffmpeg libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Physical Intelligence's openpi, pinned, installed from its own lockfile.
ARG OPENPI_REVISION=215abfb217dbac7d5f1273282331b9b1866c0479
RUN git clone https://github.com/Physical-Intelligence/openpi /opt/openpi \
    && git -C /opt/openpi checkout --detach ${OPENPI_REVISION} \
    && GIT_LFS_SKIP_SMUDGE=1 uv sync --python /usr/local/bin/python --project /opt/openpi --frozen --no-dev
COPY --from=weights /opt/openpi-data /opt/openpi-data
COPY policy/Pi_05/NOTICE /opt/openpi-data/NOTICE
# openpi changes this directory's mode unless it is already 0777, which a read-only disk refuses.
RUN cp /opt/openpi/LICENSE_GEMMA.txt /opt/openpi-data/ && chmod 0777 /opt/openpi-data
WORKDIR /app
COPY . /app
RUN uv pip install --python /opt/venv/bin/python --no-deps msgpack-numpy==0.4.8 -e /app \
    && python -c "from moravec_policy.policy.Pi_05.model import Model"
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/Pi_05/deploy.yml", "--host", "0.0.0.0"]
