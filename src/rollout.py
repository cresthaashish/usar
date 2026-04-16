import numpy as np
import torch


def concat_global_obs(obs_dict, agent_list):
    return np.concatenate([obs_dict[a] for a in agent_list], axis=0)


@torch.no_grad()
def collect_rollout(env, actor, critic, agent_list, device, rollout_steps=1024, gamma=0.99, lam=0.95):
    """Collect rollouts from AEC env; minimal MAPPO-ish data."""
    obs = {a: env.observe(a) for a in agent_list}
    data = {k: [] for k in ["obs", "gobs", "act", "logp", "val", "rew", "done", "agent"]}

    steps = 0
    while steps < rollout_steps:
        agent = env.agent_selection
        if agent not in agent_list:
            env.step(0)
            continue

        o = obs[agent]
        g = concat_global_obs(obs, agent_list)

        ot = torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
        gt = torch.tensor(g, dtype=torch.float32, device=device).unsqueeze(0)

        logits = actor(ot)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        logp = dist.log_prob(a)
        v = critic(gt)

        env.step(int(a.item()))
        obs[agent] = env.observe(agent)

        r = float(env.rewards[agent])
        done = bool(env.terminations[agent] or env.truncations[agent])

        data["obs"].append(o)
        data["gobs"].append(g)
        data["act"].append(int(a.item()))
        data["logp"].append(float(logp.item()))
        data["val"].append(float(v.item()))
        data["rew"].append(r)
        data["done"].append(done)
        data["agent"].append(agent)

        steps += 1
        if done:
            env.reset()
            obs = {a: env.observe(a) for a in agent_list}

    vals = np.array(data["val"], dtype=np.float32)
    rews = np.array(data["rew"], dtype=np.float32)
    dones = np.array(data["done"], dtype=np.float32)

    adv = np.zeros_like(rews)
    lastgaelam = 0.0
    for t in reversed(range(len(rews))):
        nextnonterminal = 1.0 - (dones[t] if t == len(rews) - 1 else dones[t + 1])
        nextvalue = 0.0 if t == len(rews) - 1 else vals[t + 1]
        delta = rews[t] + gamma * nextvalue * nextnonterminal - vals[t]
        lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
        adv[t] = lastgaelam

    data["adv"] = adv
    data["ret"] = adv + vals
    return data
