"""Chapters 12 and 13: REINFORCE (with or without baseline) and PPO on CartPole-v1."""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, n_out))


def returns_to_go(rewards, gamma=0.99):
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return torch.tensor(out[::-1], dtype=torch.float32)


def reinforce(episodes=500, baseline=True, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    env, policy, value = gym.make("CartPole-v1"), mlp(4, 2), mlp(4, 1)
    opt = torch.optim.Adam([*policy.parameters(), *value.parameters()], lr=lr)
    lengths = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        states, logps, rewards, done = [], [], [], False
        while not done:
            s = torch.as_tensor(obs)
            dist = Categorical(logits=policy(s))
            a = dist.sample()
            obs, r, terminated, truncated, _ = env.step(int(a))
            states.append(s); logps.append(dist.log_prob(a)); rewards.append(r)
            done = terminated or truncated
        G = returns_to_go(rewards)
        V = value(torch.stack(states)).squeeze(1)
        weight = G - V.detach() if baseline else G       # detach: the critic is a constant here
        loss = -(torch.stack(logps) * weight).mean() + 0.5 * ((G - V) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        lengths.append(len(rewards))
    return np.array(lengths)


def gae(rewards, values, ends, last_value, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation, computed backward."""
    adv, running = np.zeros(len(rewards), dtype=np.float32), 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * (1 - ends[t]) - values[t]
        running = delta + gamma * lam * (1 - ends[t]) * running
        adv[t] = running
    return adv


def ppo(total_steps=60_000, rollout=1024, epochs=10, batch=64, clip=0.2, gamma=0.99,
        lr=3e-4, seed=0):
    torch.manual_seed(seed)
    env, policy, value = gym.make("CartPole-v1"), mlp(4, 2), mlp(4, 1)
    opt = torch.optim.Adam([*policy.parameters(), *value.parameters()], lr=lr)
    obs, _ = env.reset(seed=seed)
    length, lengths, curve = 0, [], []
    for _ in range(total_steps // rollout):
        S, A, LP, R, D, V = [], [], [], [], [], []
        for _ in range(rollout):                                  # 1. collect with the old policy
            s = torch.as_tensor(obs)
            with torch.no_grad():
                dist, v = Categorical(logits=policy(s)), float(value(s))
            a = dist.sample()
            obs, r, terminated, truncated, _ = env.step(int(a))
            length += 1
            if truncated and not terminated:                      # time limit: add the lost future
                with torch.no_grad():
                    r += gamma * float(value(torch.as_tensor(obs)))
            S.append(s); A.append(a); LP.append(dist.log_prob(a))
            R.append(r); D.append(float(terminated or truncated)); V.append(v)
            if D[-1]:
                lengths.append(length); length = 0
                obs, _ = env.reset()
        with torch.no_grad():
            last = float(value(torch.as_tensor(obs)))
        adv = torch.as_tensor(gae(R, V, D, last, gamma))          # 2. advantages
        ret = adv + torch.tensor(V)
        S, A, LP = torch.stack(S), torch.stack(A), torch.stack(LP)
        for _ in range(epochs):                                   # 3. several clipped updates
            for idx in torch.randperm(rollout).split(batch):
                dist = Categorical(logits=policy(S[idx]))
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                ad = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
                surrogate = torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad)
                v_loss = ((value(S[idx]).squeeze(1) - ret[idx]) ** 2).mean()
                loss = -surrogate.mean() + 0.5 * v_loss - 0.01 * dist.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_([*policy.parameters(), *value.parameters()], 0.5)
                opt.step()
        curve.append(np.mean(lengths[-20:]))
    return np.array(curve)


if __name__ == "__main__":
    for b in (False, True):
        runs = [reinforce(baseline=b, seed=s)[-100:].mean() for s in range(5)]
        print(f"REINFORCE baseline={b}: last-100 mean per seed {np.round(runs)}")
    for s in range(3):
        c = ppo(seed=s)
        print(f"PPO seed {s}: {c[0]:.0f} -> {c[-1]:.0f} steps (best {c.max():.0f})")
