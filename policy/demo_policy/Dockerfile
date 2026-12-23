# syntax=docker/dockerfile:1
FROM python:3.12.12-slim-bookworm
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir -e .
USER 10001:10001
EXPOSE 6000
CMD ["python", "setup_policy_server.py", "--config_path", "policy/demo_policy/deploy.yml", "--host", "0.0.0.0"]
