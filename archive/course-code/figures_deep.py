"""Figures of chapters 10 to 14. Needs torch. Training uses 2 processes.

Run: python figures_deep.py          trains what is missing, then draws
     python figures_deep.py draw     redraws from the saved results
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET, save

CACHE = Path(__file__).with_name("results_deep.json")
DQN = {"replay + target": (True, True), "no target network": (True, False),
       "no replay": (False, True), "neither": (False, False)}


def job(task):
    import torch
    torch.set_num_threads(1)
    kind, arg, seed = task
    if kind == "dqn":
        from dqn import train
        return train(use_replay=DQN[arg][0], use_target=DQN[arg][1], seed=seed)[1].tolist()
    from policy_gradient import ppo, reinforce
    if kind == "reinforce":
        return reinforce(baseline=arg == "with baseline", seed=seed).tolist()
    return ppo(seed=seed).tolist()


def train_all():
    tasks = [("dqn", k, s) for k in DQN for s in range(5)]
    tasks += [("reinforce", k, s) for k in ("no baseline", "with baseline") for s in range(5)]
    tasks += [("ppo", "ppo", s) for s in range(5)]
    done = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [t for t in tasks if "|".join(map(str, t)) not in done]
    with ProcessPoolExecutor(2) as pool:
        futures = {pool.submit(job, t): t for t in todo}
        for f in as_completed(futures):              # save after every run: safe to interrupt
            done["|".join(map(str, futures[f]))] = f.result()
            CACHE.write_text(json.dumps(done))


def load():
    """Group the saved curves by method."""
    out = {}
    for key, curve in sorted(json.loads(CACHE.read_text()).items()):
        out.setdefault(key.rsplit("|", 1)[0], []).append(curve)
    return out


def band(ax, x, runs, color, label):
    runs = np.asarray(runs, dtype=float)
    ax.fill_between(x, runs.min(0), runs.max(0), color=color, alpha=0.15, lw=0)
    ax.plot(x, runs.mean(0), color=color, lw=2, label=label)


def draw(res):
    from nstep_linear import random_walk_nstep
    fig, ax = plt.subplots(figsize=(7, 4))
    alphas = np.arange(0.05, 1.01, 0.05)
    for n, c in ((1, BLUE), (4, ORANGE), (16, AQUA)):
        e = [np.mean([random_walk_nstep(n, a, seed=s) for s in range(50)]) for a in alphas]
        ax.plot(alphas, e, color=c, lw=2, label=f"n = {n}")
    ax.set(xlabel="learning rate α", ylabel="RMS error, first 10 episodes", ylim=(0.2, 0.65))
    ax.set_title("Random walk, 19 states: a middle n is best", loc="left")
    ax.legend()
    save(fig, "10-nstep.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    x = np.arange(1, 21) * 2.5
    for ax, k, c in zip(axes.flat, DQN, (BLUE, ORANGE, AQUA, VIOLET)):
        for run in res[f"dqn|{k}"]:
            ax.plot(x, run, color=c, lw=1, alpha=0.35)
        ax.plot(x, np.mean(res[f"dqn|{k}"], 0), color=c, lw=2.5)
        ax.set_title(k, loc="left")
        ax.set_ylim(0, 520)
    for ax in axes[1]:
        ax.set_xlabel("environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy test return")
    fig.suptitle("DQN on CartPole: thin = one seed, thick = mean of 5", x=0.02, ha="left",
                 color=INK, fontweight="bold")
    save(fig, "11-dqn-ablation.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, c in (("no baseline", ORANGE), ("with baseline", BLUE)):
        runs = [np.convolve(r, np.ones(50) / 50, "valid") for r in res[f"reinforce|{k}"]]
        band(ax, np.arange(len(runs[0])) + 50, runs, c, k)
    ax.set(xlabel="episode", ylabel="episode length (mean of 50)")
    ax.set_title("REINFORCE on CartPole, 5 seeds (band = min to max)", loc="left")
    ax.legend(loc="upper left")
    save(fig, "12-reinforce-baseline.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    r = np.linspace(0, 2, 201)
    for ax, adv, name in ((axes[0], 1, "good action (A = +1)"), (axes[1], -1, "bad action (A = −1)")):
        ax.plot(r, r * adv, color=MUTED, lw=1.5, ls="--", label="no clip: ratio × A")
        ax.plot(r, np.minimum(r * adv, r.clip(0.8, 1.2) * adv), color=BLUE, lw=2.5, label="PPO objective")
        ax.plot(1, adv, "o", color=INK, ms=7)
        ax.set(xlabel="ratio: new probability / old probability")
        ax.set_title(name, loc="left")
    axes[0].set_ylabel("objective (maximize)")
    axes[0].legend(loc="upper left")
    save(fig, "13-ppo-clip.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    runs = np.array(res["ppo|ppo"])
    band(ax, (np.arange(runs.shape[1]) + 1) * 1.024, runs, BLUE, "PPO")
    ax.set(xlabel="environment steps (thousands)", ylabel="episode length (last 20)", ylim=(0, 520))
    ax.set_title("PPO on CartPole, 5 seeds (band = min to max)", loc="left")
    save(fig, "13-ppo-curve.png")

    # output of `sim_to_real.py <seed>` for seeds 0 to 4
    scales = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
    fixed = [[-88, -93, -143, -185, -594, -802], [-87, -97, -140, -183, -421, -818],
             [-83, -93, -139, -182, -504, -887], [-96, -97, -139, -298, -544, -790],
             [-88, -95, -144, -318, -868, -978]]
    rand = [[-83, -92, -140, -243, -798, -909], [-92, -93, -144, -188, -256, -653],
            [-80, -90, -146, -203, -571, -794], [-81, -96, -143, -192, -640, -849],
            [-63, -91, -144, -188, -572, -852]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axvspan(0.6, 1.4, color="#f0f0f0", lw=0)
    ax.text(1.0, -960, "mass and length ranges used in training", ha="center", color=MUTED)
    band(ax, scales, fixed, ORANGE, "trained on the nominal pendulum")
    band(ax, scales, rand, BLUE, "trained with randomization")
    ax.set(xlabel="test scale of mass and length", ylabel="test return")
    ax.set_title("SAC on Pendulum, 5 seeds (band = min to max)", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.12))
    save(fig, "14-randomization.png")
    print("mean fixed", np.mean(fixed, 0), "mean randomized", np.mean(rand, 0))


if __name__ == "__main__":
    if "draw" not in sys.argv:
        train_all()
    res = load()
    for k, v in res.items():
        tail = [round(float(np.mean(r[-100:] if k.startswith("reinforce") else r[-1:]))) for r in v]
        best = [round(float(np.max(r))) for r in v]
        print(f"{k:28s} last {tail} best {best}")
    draw(res)
