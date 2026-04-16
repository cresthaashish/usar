import copy
import random
import numpy as np
import torch


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rollout_k_steps(base_env, policy_fn, agents, k=30, mask_agent=None, seed=123):
    """
    Deterministic rollout:
    - never mutates the passed env (uses deepcopy)
    - fixed seeds
    - runs for k * len(agents) AEC steps (so it's comparable across agent counts)
    """
    set_seeds(seed)
    env = copy.deepcopy(base_env)

    total = 0.0
    horizon = k * max(1, len(agents))

    for _ in range(horizon):
        a = env.agent_selection

        # stop if this agent is done
        if all(env.terminations[x] or env.truncations[x] for x in agents):
            break

        # handle any unexpected agent names safely
        if a not in agents:
            env.step(0)
            continue

        if mask_agent is not None and a == mask_agent:
            act = 4  # masked agent forced to default action
        else:
            obs = env.observe(a)
            act = int(policy_fn(a, obs))  # policy_fn should be deterministic (argmax) for explanations

        env.step(act)
        total += float(env.rewards[a])

    return total


def approximate_shapley(env, policy_fn, agents, k=30, seed=123):
    """
    Stable Shapley-like masking:
    - freeze a single snapshot (snapshot = deepcopy(env))
    - compare v_all vs v_mask from the SAME snapshot and SAME seed
    """
    snapshot = copy.deepcopy(env)

    v_all = rollout_k_steps(snapshot, policy_fn, agents, k=k, mask_agent=None, seed=seed)

    contrib = {}
    for a in agents:
        v_mask = rollout_k_steps(snapshot, policy_fn, agents, k=k, mask_agent=a, seed=seed)
        contrib[a] = v_all - v_mask

    s = sum(abs(v) for v in contrib.values()) + 1e-9
    contrib_norm = {a: (v / s) for a, v in contrib.items()}

    return {"v_all": v_all, "raw": contrib, "norm": contrib_norm}