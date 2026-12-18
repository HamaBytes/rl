"""Chapters 13 and 14: SAC on Pendulum, domain randomization, export to C."""
import subprocess
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC


class RandomizePendulum(gym.Wrapper):
    """Each reset draws a new mass and a new length around the nominal values."""

    def __init__(self, env, spread=0.4, seed=0):
        super().__init__(env)
        self.rng, self.spread = np.random.default_rng(seed), spread
        self.m0, self.l0 = env.unwrapped.m, env.unwrapped.l

    def reset(self, **kwargs):
        u = self.env.unwrapped
        u.m = self.m0 * (1 + self.rng.uniform(-self.spread, self.spread))
        u.l = self.l0 * (1 + self.rng.uniform(-self.spread, self.spread))
        return self.env.reset(**kwargs)


def train(randomize, seed, steps=15_000):
    env = gym.make("Pendulum-v1")
    if randomize:
        env = RandomizePendulum(env, seed=seed)
    return SAC("MlpPolicy", env, learning_rate=1e-3, seed=seed, device="cpu",
               policy_kwargs={"net_arch": [64, 64]}).learn(steps)


def evaluate(model, scale=1.0, episodes=30):
    """Mean return when mass and length are both multiplied by scale."""
    env, total = gym.make("Pendulum-v1"), 0.0
    env.unwrapped.m, env.unwrapped.l = scale, scale
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(action)
            total, done = total + float(r), terminated or truncated
    return total / episodes


C_CODE = """#include <math.h>
#include <stdio.h>
{arrays}
static void layer(const float *W, const float *b, const float *x, float *y, int in, int out) {{
    for (int i = 0; i < out; i++) {{
        y[i] = b[i];
        for (int j = 0; j < in; j++) y[i] += W[i * in + j] * x[j];
    }}
}}
static float policy(const float obs[3]) {{
    float h1[64], h2[64], mu[1];
    layer(W0, b0, obs, h1, 3, 64);
    for (int i = 0; i < 64; i++) h1[i] = fmaxf(h1[i], 0.0f);   /* ReLU */
    layer(W1, b1, h1, h2, 64, 64);
    for (int i = 0; i < 64; i++) h2[i] = fmaxf(h2[i], 0.0f);
    layer(W2, b2, h2, mu, 64, 1);
    return 2.0f * tanhf(mu[0]);                                /* torque in [-2, 2] */
}}
int main(void) {{
    float o[3];
    while (scanf("%f %f %f", o, o + 1, o + 2) == 3) printf("%.7f\\n", policy(o));
    return 0;
}}
"""


def export_to_c(model):
    """Write the actor as C, compile it, return the largest difference with PyTorch."""
    actor = model.policy.actor
    layers = [actor.latent_pi[0], actor.latent_pi[2], actor.mu]
    arrays, n = [], 0
    for i, lin in enumerate(layers):
        for name, t in ((f"W{i}", lin.weight), (f"b{i}", lin.bias)):
            v = t.detach().numpy().ravel()
            n += v.size
            arrays.append(f"static const float {name}[{v.size}] = {{"
                          + ",".join(f"{x:.9e}f" for x in v) + "};")
    obs = np.array([gym.make("Pendulum-v1").observation_space.sample() for _ in range(200)])
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d, "policy.c"), Path(d, "policy")
        src.write_text(C_CODE.format(arrays="\n".join(arrays)))
        subprocess.run(["gcc", "-O2", str(src), "-o", str(exe), "-lm"], check=True)
        text = "\n".join(" ".join(f"{x:.9g}" for x in o) for o in obs)
        out = subprocess.run([str(exe)], input=text, capture_output=True, text=True, check=True)
    c = np.array(out.stdout.split(), dtype=float)
    py = model.predict(obs, deterministic=True)[0].ravel()
    return n, np.abs(c - py).max()


if __name__ == "__main__":
    torch.set_num_threads(2)
    scales = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for randomize in (False, True):
        model = train(randomize, seed)
        print(f"randomized={randomize} seed={seed}:",
              {s: round(evaluate(model, s)) for s in scales}, flush=True)
    n, gap = export_to_c(model)
    print(f"C export: {n} weights = {4 * n / 1024:.1f} KiB float32, max |C - PyTorch| = {gap:.1e}")
