# planner

A hosted language model decides what to do next, and `small_franka`, in the same container, does the moving. About once a second of robot time the language model gets the two pictures and a few facts, and answers `pick`, `place` or `done`. The small model gets that step as its instruction.

```sh
docker build --platform linux/amd64 -f policy/planner/Dockerfile -t planner:local .
export MODEL_API_KEY=...
moravec-validate policy/planner --run --image planner:local --model anthropic/claude-opus-5.5 --model-url https://openrouter.ai/api/v1
python sim/run.py policy/planner --image planner:local --model anthropic/claude-opus-5.5 --model-url https://openrouter.ai/api/v1
```

Any OpenAI-style endpoint works. The container has no network and no key: a station relays the calls ([how](../../INTEGRATION.md#calling-a-hosted-model)). Each answer takes a second or two. In simulation and in hosted evaluations with a model, the robot waits for it.

To use it with your own model, replace `SmallModel` in `model.py` and the list of `STEPS`.
