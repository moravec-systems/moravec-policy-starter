# llm_agent_yam

A hosted language model moves two YAM arms by itself. Each turn it gets the camera pictures and where both grippers are, and answers with one tool call: where to move next, in metres and degrees. The policy turns that into a smooth motion of the gripper.

```sh
docker build --platform linux/amd64 -f policy/llm_agent_yam/Dockerfile -t llm-agent-yam:local .
export MODEL_API_KEY=...
moravec-validate policy/llm_agent_yam --run --image llm-agent-yam:local --model openai/gpt-6.2-astra --model-url https://openrouter.ai/api/v1
python sim/run.py policy/llm_agent_yam --image llm-agent-yam:local --seconds 180 --model openai/gpt-6.2-astra --model-url https://openrouter.ai/api/v1
```

It needs a strong vision model with tool calling, and takes one call per move, so a slow episode with an expensive model can cost $10. `--max-model-calls` limits it (100 by default). The container has no network and no key: a station relays the calls ([how](../../INTEGRATION.md#calling-a-hosted-model)).

The robot's description, workspace and speed limits are in `deploy.yml`. The prompt and tools are in `model.py`. For one Franka arm, see [llm_agent](../llm_agent).
