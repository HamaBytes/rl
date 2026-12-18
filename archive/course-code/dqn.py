"""Chapter 11: DQN on CartPole-v1, with switches for the ablation."""
import collections
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


def make_net(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out))


def evaluate(net, n_episodes=20, seed=10_000):
    env, total = gym.make("CartPole-v1"), 0.0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            with torch.no_grad():
                a = int(net(torch.as_tensor(obs)).argmax())
            obs, r, terminated, truncated, _ = env.step(a)
            total, done = total + r, terminated or truncated
    return total / n_episodes


def train(steps=50_000, gamma=0.99, batch=64, use_replay=True, use_target=True,
          double=False, seed=0):
    random.seed(seed); torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    online, target = make_net(4, 2), make_net(4, 2)
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=5e-4)
    memory = collections.deque(maxlen=50_000 if use_replay else batch)
    obs, _ = env.reset(seed=seed)
    curve = []
    for step in range(1, steps + 1):
        eps = max(0.05, 1.0 - step / 10_000)
        if random.random() < eps:
            a = int(env.action_space.sample())
        else:
            with torch.no_grad():
                a = int(online(torch.as_tensor(obs)).argmax())
        obs2, r, terminated, truncated, _ = env.step(a)
        memory.append((obs, a, r, obs2, float(terminated)))   # terminated only, NOT truncated
        obs = env.reset()[0] if terminated or truncated else obs2

        if step > 1_000:
            # without replay: learn from the latest, correlated transitions
            sample = random.sample(memory, batch) if use_replay else list(memory)
            s, acts, rew, s2, end = (torch.as_tensor(np.array(x)) for x in zip(*sample))
            bootstrap = target if use_target else online
            with torch.no_grad():
                if double:      # online net picks the action, target net values it
                    best = online(s2).argmax(1, keepdim=True)
                    future = bootstrap(s2).gather(1, best).squeeze(1)
                else:
                    future = bootstrap(s2).max(1).values
                y = (rew + gamma * (1 - end) * future).float()
            q = online(s).gather(1, acts.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y)         # Huber loss
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            opt.step()
        if step % 500 == 0:
            target.load_state_dict(online.state_dict())
        if step % 2_500 == 0:
            curve.append(evaluate(online))
    return online, np.array(curve)


if __name__ == "__main__":
    for seed in range(3):
        _, curve = train(seed=seed)
        print(f"seed {seed}: best {curve.max():.0f}, last {curve[-1]:.0f}, curve {curve.astype(int)}")
