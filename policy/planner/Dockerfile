# syntax=docker/dockerfile:1
# CPU only, the small model's weights inside. Build from the repository root:
#   docker build --platform linux/amd64 -f policy/planner/Dockerfile -t planner:local .
FROM python:3.12.12-slim-bookworm
WORKDIR /app
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY . /app
RUN pip install --no-cache-dir -e .
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/planner/deploy.yml", "--host", "0.0.0.0"]
