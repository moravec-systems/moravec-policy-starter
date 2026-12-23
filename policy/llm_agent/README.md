# llm_agent

A hosted language model moves a Franka arm by itself. Each turn it gets the camera pictures and where the gripper is, and answers with one tool call: where to move next, in metres and degrees. The policy turns that into a smooth motion of the gripper.

```sh
docker build --platform linux/amd64 -f policy/llm_agent/Dockerfile -t llm-agent:local .
export MODEL_API_KEY=...
moravec-validate policy/llm_agent --run --image llm-agent:local --model openai/gpt-6.2-astra --model-url https://openrouter.ai/api/v1
python sim/run.py policy/llm_agent --image llm-agent:local --seconds 180 --model openai/gpt-6.2-astra --model-url https://openrouter.ai/api/v1
```

It needs a strong vision model with tool calling, and takes one call per move, so a slow episode with an expensive model can cost $10. `--max-model-calls` limits it (100 by default). The container has no network and no key: a station relays the calls ([how](../../INTEGRATION.md#calling-a-hosted-model)).

The robot's description, workspace and speed limits are in `deploy.yml`. The prompt and tools are in `model.py`. For two arms, see [llm_agent_yam](../llm_agent_yam).
