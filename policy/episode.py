"""Shared evaluator loops for the starter policies."""
from collections import deque


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        if not actions:
            raise ValueError("Expected a nonempty action chunk")
        for i, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                return
            if i + 1 < len(actions):
                model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())


def eval_one_episode_batch(TASK_ENV, model_client):
    """Step in lockstep, replanning only for environments out of actions."""
    model_client.call(func_name="reset")
    pending = {}
    while not TASK_ENV.is_episode_end():
        active = list(TASK_ENV.get_running_env_idx_list())
        if not active:
            return
        pending = {idx: pending[idx] for idx in active if pending.get(idx)}
        observations = []
        for idx, obs in zip(active, TASK_ENV.get_obs_batch(active), strict=True):
            if obs.get("env_idx", idx) != idx:
                raise ValueError(f"Expected observation for environment {idx}")
            observations.append(dict(obs, env_idx=idx))
        model_client.call(func_name="update_obs_batch", obs=observations)
        ready = [idx for idx in active if idx not in pending]
        if ready:
            chunks = model_client.call(func_name="get_action_batch", obs=ready)
            if len(chunks) != len(ready) or any(not chunk for chunk in chunks):
                raise ValueError("Expected one nonempty action chunk per requested environment")
            pending.update((idx, deque(chunk)) for idx, chunk in zip(ready, chunks))
        TASK_ENV.take_action_batch([pending[idx].popleft() for idx in active], active)
