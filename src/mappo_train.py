import os
import csv
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from .env_usar import USARGridEnv
from .models import Actor, CentralCritic
from .rollout import collect_rollout


@torch.no_grad()
def evaluate(env, actor, episodes=20, max_steps=250, device="cpu"):
    results = []
    for _ in range(episodes):
        env.reset()
        total_reward = 0.0

        for _ in range(max_steps * len(env.agents)):
            a = env.agent_selection
            obs = env.observe(a)
            ot = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            logits = actor(ot)
            dist = torch.distributions.Categorical(logits=logits)
            act = int(dist.sample().item())
            env.step(act)

            total_reward += float(env.rewards[a])

            if env.terminations[a] or env.truncations[a]:
                break

        success = int(len(env.found_survivors) == len(env.survivors))
        coverage = len(env.visited) / (env.grid_size * env.grid_size)

        results.append({
            "episode_reward": total_reward,
            "success": success,
            "steps": env.t,
            "first_survivor_step": -1 if env.first_survivor_step is None else env.first_survivor_step,
            "collisions": env.collisions,
            "hazard_entries": env.hazard_entries,
            "coverage": coverage,
            "scans": env.scans
        })

    agg = {
        "reward_mean": float(np.mean([r["episode_reward"] for r in results])),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "steps_mean": float(np.mean([r["steps"] for r in results])),
        "first_survivor_mean": float(np.mean([r["first_survivor_step"] for r in results if r["first_survivor_step"] >= 0])) if any(r["first_survivor_step"]>=0 for r in results) else -1.0,
        "collisions_mean": float(np.mean([r["collisions"] for r in results])),
        "hazards_mean": float(np.mean([r["hazard_entries"] for r in results])),
        "coverage_mean": float(np.mean([r["coverage"] for r in results])),
        "scans_mean": float(np.mean([r["scans"] for r in results])),
    }
    return agg


def ppo_update(actor, critic, opt_a, opt_c, batch, device, clip=0.1, vf_coef=0.5, ent_coef=0.03, epochs=6, bs=256):
    obs = torch.tensor(np.array(batch["obs"]), dtype=torch.float32, device=device)
    gobs = torch.tensor(np.array(batch["gobs"]), dtype=torch.float32, device=device)
    act = torch.tensor(np.array(batch["act"]), dtype=torch.int64, device=device)
    old_logp = torch.tensor(np.array(batch["logp"]), dtype=torch.float32, device=device)
    adv = torch.tensor(np.array(batch["adv"]), dtype=torch.float32, device=device)
    ret = torch.tensor(np.array(batch["ret"]), dtype=torch.float32, device=device)

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = obs.shape[0]
    idx = np.arange(n)

    for _ in range(epochs):
        np.random.shuffle(idx)
        for start in range(0, n, bs):
            j = idx[start:start+bs]

            logits = actor(obs[j])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[j])
            ratio = torch.exp(logp - old_logp[j])

            surr1 = ratio * adv[j]
            surr2 = torch.clamp(ratio, 1-clip, 1+clip) * adv[j]
            policy_loss = -torch.min(surr1, surr2).mean()

            ent = dist.entropy().mean()

            v = critic(gobs[j])
            value_loss = F.mse_loss(v, ret[j])

            loss = policy_loss + vf_coef * value_loss - ent_coef * ent

            opt_a.zero_grad()
            opt_c.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            opt_a.step()
            opt_c.step()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = USARGridEnv(grid_size=12, n_agents=3, n_survivors=3, n_obstacles=14, n_hazards=6, max_steps=250, noise_std=0.00, scan_radius=8)
    agents = env.agents
    obs_dim = env.observation_spaces[agents[0]].shape[0]
    act_dim = env.action_spaces[agents[0]].n
    global_dim = obs_dim * len(agents)

    actor = Actor(obs_dim, act_dim).to(device)
    critic = CentralCritic(global_dim).to(device)

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)

    os.makedirs("runs/checkpoints", exist_ok=True)
    os.makedirs("runs/logs", exist_ok=True)

    metrics_path = "runs/logs/metrics.csv"
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "timestamp","iter","reward_mean","success_rate","steps_mean","first_survivor_mean",
                "collisions_mean","hazards_mean","coverage_mean","scans_mean"
            ])
            w.writeheader()

    for it in trange(100, desc="Training iters"):
        batch = collect_rollout(env, actor, critic, agents, device, rollout_steps=2048)
        ppo_update(actor, critic, opt_a, opt_c, batch, device)

        if (it + 1) % 10 == 0:
            ckpt = {"actor": actor.state_dict(), "critic": critic.state_dict()}
            torch.save(ckpt, f"runs/checkpoints/ckpt_{it+1}.pt")

            agg = evaluate(env, actor, episodes=20, max_steps=250, device=device)
            row = {"timestamp": datetime.utcnow().isoformat(), "iter": it + 1, **agg}
            with open(metrics_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=row.keys())
                w.writerow(row)

    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, "runs/checkpoints/final.pt")
    print("Saved runs/checkpoints/final.pt")


if __name__ == "__main__":
    main()
