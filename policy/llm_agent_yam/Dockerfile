# syntax=docker/dockerfile:1
# CPU only; no weights, no key. Build from the repository root:
#   docker build --platform linux/amd64 -f policy/llm_agent_yam/Dockerfile -t llm-agent-yam:local .
FROM python:3.12.12-slim-bookworm
WORKDIR /app
RUN pip install --no-cache-dir openai==3.46.0 pillow==13.0.0
COPY . /app
RUN pip install --no-cache-dir -e .
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/llm_agent_yam/deploy.yml", "--host", "0.0.0.0"]
