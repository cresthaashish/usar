import numpy as np
import torch

FEATURE_NAMES = [
    "x_norm",
    "y_norm",
    "vx",
    "vy",
    "nearest_survivor_dist",
    "nearest_obstacle_dist",
    "nearest_hazard_dist",
    "teammate_mean_dist",
    "last_team_reward",
]


@torch.no_grad()
def causal_feature_attribution(actor, obs, target_action=None, device="cpu", n_samples=20, sigma=0.15):
    obs = np.array(obs, dtype=np.float32)
    ot = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    logits = actor(ot)
    dist = torch.distributions.Categorical(logits=logits)
    base_probs = dist.probs.squeeze(0).detach().cpu().numpy()

    if target_action is None:
        target_action = int(np.argmax(base_probs))

    base_p = float(base_probs[target_action])

    scores = []
    for j in range(len(obs)):
        deltas = []
        for _ in range(n_samples):
            o2 = obs.copy()
            o2[j] = np.clip(np.random.normal(o2[j], sigma), -1.0, 1.0)
            o2t = torch.tensor(o2, dtype=torch.float32, device=device).unsqueeze(0)
            d2 = torch.distributions.Categorical(logits=actor(o2t))
            p2 = float(d2.probs.squeeze(0)[target_action].detach().cpu().numpy())
            deltas.append(base_p - p2)
        scores.append((FEATURE_NAMES[j], float(np.mean(deltas)), float(np.std(deltas))))

    scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return {"target_action": target_action, "base_p": base_p, "scores": scores}
