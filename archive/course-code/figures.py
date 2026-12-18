"""Regenerates every figure of chapters 01 to 09d in course/assets/.

Run from rl-lab/:  .venv/bin/python archive/course-code/figures.py
"""
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from tabular import mc_control, moving_average, q_from_v, td_control, value_iteration

OUT = Path(__file__).parents[2] / "course" / "assets"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 160,
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": MUTED,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name, flush=True)


def car_step(x, v, a):
    """MountainCar-v0 physics, same equations as gymnasium 1.4.0."""
    v = min(max(v + (a - 1) * 0.001 - 0.0025 * math.cos(3 * x), -0.07), 0.07)
    x = min(max(x + v, -1.2), 0.6)
    return x, (0.0 if x == -1.2 and v < 0 else v)


def drive(controller, x=-0.5, steps=200):
    path = [(x, 0.0)]
    while len(path) <= steps and path[-1][0] < 0.5:
        path.append(car_step(*path[-1], controller(*path[-1])))
    return np.array(path)


ALWAYS_RIGHT = drive(lambda x, v: 2)
PUMP = drive(lambda x, v: 2 if v >= 0 else 0)


def hill_force():
    x = np.linspace(-1.2, 0.6, 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.5))
    a.plot(x, np.sin(3 * x), color=INK)
    a.axvspan(-0.6, -0.4, color=BLUE, alpha=0.18, lw=0)
    a.text(-0.5, -0.55, "start", ha="center", color=INK)
    a.plot(0.5, math.sin(1.5), "^", ms=10, color=ORANGE)
    a.annotate("flag (x = 0.5)", (0.5, math.sin(1.5)), (-0.28, 0.93), color=INK)
    a.set(title="The valley", xlabel="position x", ylabel="height sin(3x)", ylim=(-1.15, 1.25))
    g = -0.0025 * np.cos(3 * x)
    b.axhspan(-0.001, 0.001, color=ORANGE, alpha=0.2, lw=0)
    b.plot(x, g, color=BLUE)
    b.text(-1.17, 0.00012, "engine: ±0.001", color=INK, va="bottom")
    b.text(-0.17, -0.00285, "gravity", color=INK)
    b.set(title="Speed change per step", xlabel="position x", ylabel="velocity change", ylim=(-0.0031, 0.0029))
    save(fig, "01-valley-and-force.png")


def phase():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(*PUMP.T, color=BLUE, label=f"push where you move: flag after {len(PUMP) - 1} steps")
    ax.plot(*ALWAYS_RIGHT.T, color=ORANGE, label="always push right: never arrives")
    ax.plot(-0.5, 0, "o", ms=8, color=INK)
    ax.annotate("start", (-0.5, 0), (-0.47, 0.004))
    ax.axvline(0.5, color=MUTED, ls="--", lw=1.2)
    ax.text(0.485, -0.05, "flag", ha="right", color=MUTED)
    ax.set(title="Two controllers in the (position, velocity) plane", xlabel="position x", ylabel="velocity v", ylim=(-0.06, 0.095))
    ax.legend(loc="upper left")
    save(fig, "01-phase-plane.png")


def gamma_horizon():
    T = np.arange(1, 201)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1))
    for ax, g in zip(axes, (0.99, 0.9, 0.55)):
        ax.plot(T, -(1 - g ** T) / (1 - g), color=BLUE)
        ax.set(title=f"γ = {g}", xlabel="steps to the flag", ylim=(-1.08 / (1 - g), 0))
    axes[0].set_ylabel("value of the state")
    save(fig, "01-gamma-horizon.png")


def value_iteration_spread():
    P = gym.make("FrozenLake-v1").unwrapped.P
    policy, V_star, sweeps = value_iteration(P)
    V, shots = np.zeros(16), {}
    for k in range(1, 51):
        for s in P:
            V[s] = q_from_v(P, V, s, 0.99).max()
        if k in (1, 5, 50):
            shots[f"sweep {k}"] = V.copy()
    shots[f"converged (sweep {sweeps})"] = V_star
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    holes, arrows = {5, 7, 11, 12}, "←↓→↑"
    for ax, (name, v) in zip(axes, shots.items()):
        ax.imshow(v.reshape(4, 4), cmap=BLUES, vmin=0, vmax=1)
        for s in range(16):
            r, c = divmod(s, 4)
            label = "hole" if s in holes else "goal" if s == 15 else f"{v[s]:.2f}"
            if name.startswith("conv") and s not in holes and s != 15:
                label += "\n" + arrows[policy[s]]
            ax.text(c, r, label, ha="center", va="center", fontsize=9,
                    color="white" if v[s] > 0.45 else INK)
        ax.set(title=name, xticks=[], yticks=[]); ax.grid(False)
    save(fig, "02-value-iteration.png")


def _lake(job):
    method, alpha, seed, episodes = job
    env = gym.make("FrozenLake-v1")
    if method == "mc":
        return mc_control(env, episodes, seed=seed)[1]
    return td_control(env, episodes, method, alpha=alpha, seed=seed)[1]


def band(ax, curves, color, label, window):
    m = np.array([moving_average(c, window) for c in curves])
    x = np.arange(m.shape[1]) + window
    ax.plot(x, m.mean(0), color=color, label=label)
    ax.fill_between(x, m.min(0), m.max(0), color=color, alpha=0.18, lw=0)


def lake_curves(pool):
    jobs = [("mc", 0, s, 20_000) for s in range(5)] + [("q_learning", a, s, 20_000)
            for a in (0.1, 0.01, 0.8) for s in range(5)]
    res = list(pool.map(_lake, jobs))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    band(ax, res[5:10], BLUE, "Q-learning", 500)
    band(ax, res[:5], ORANGE, "Monte Carlo", 500)
    ax.set(title="Slippery FrozenLake, 5 seeds (line = mean, band = min to max)",
           xlabel="training episode", ylabel="success rate (last 500)", ylim=(0, 0.8))
    ax.legend(loc="upper left")
    save(fig, "03-mc-vs-td.png")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (a, c) in enumerate(((0.1, BLUE), (0.01, ORANGE), (0.8, AQUA))):
        band(ax, res[5 + 5 * i:10 + 5 * i], c, f"α = {a}", 500)
    ax.set(title="Effect of the learning rate, slippery FrozenLake, 5 seeds",
           xlabel="training episode", ylabel="success rate (last 500)", ylim=(0, 0.8))
    ax.legend(loc="upper left")
    save(fig, "04-learning-rate.png")


def td_error():
    fig, axes = plt.subplots(2, 1, figsize=(8, 3.3), sharex=True)
    for ax, target, name in zip(axes, (-15.85, -25.75), ("better than expected", "worse than expected")):
        old, new = -20.0, -20 + 0.1 * (target + 20)
        ax.axhline(0, color="#bdbdbd", lw=1.5)
        ax.annotate("", (target, 0), (old, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
        ax.plot(old, 0, "o", ms=10, color=INK); ax.plot(target, 0, "D", ms=9, color=ORANGE)
        ax.plot(new, 0, "o", ms=8, color=BLUE)
        ax.text(old, 0.5, "old guess −20", ha="center")
        ax.text(target, 0.5, f"target {target:.2f}".replace("-", "−"), ha="center")
        ax.text(new, -0.85, f"new guess {new:.3f}".replace("-", "−"), ha="center")
        ax.text((old + target) / 2, 0.14, f"δ = {target - old:+.2f}".replace("-", "−"), ha="center", va="bottom", color=MUTED)
        ax.set(title=name, ylim=(-1.1, 1), yticks=[], xlim=(-28, -13)); ax.grid(False)
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("value of Q(s,a)")
    save(fig, "04-td-error.png")


def _cliff(job):
    method, seed = job
    return td_control(gym.make("CliffWalking-v1"), 500, method, alpha=0.5, gamma=1.0,
                      eps_start=0.1, eps_min=0.1, eps_decay=1.0, seed=seed)


def cliff(pool):
    n = 50
    res = list(pool.map(_cliff, [(m, s) for m in ("q_learning", "sarsa") for s in range(n)]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1, 1.35]})
    for i, (name, color) in enumerate((("Q-learning", BLUE), ("SARSA", ORANGE))):
        runs = res[i * n:(i + 1) * n]
        curve = moving_average(np.mean([r for _, r in runs], axis=0), 10)
        a.plot(np.arange(len(curve)) + 10, curve, color=color, label=name)
        print(f"cliff {name}: online reward, last 100 episodes = "
              f"{np.mean([r[-100:].mean() for _, r in runs]):.1f}")
        Q = np.mean([q for q, _ in runs], axis=0)          # average table over the seeds
        s, path = 36, [36]
        while s != 47 and len(path) < 60:
            r, c = divmod(s, 12)
            dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[int(Q[s].argmax())]
            s = min(max(r + dr, 0), 3) * 12 + min(max(c + dc, 0), 11)
            path.append(s)
        print(f"cliff {name}: greedy path = {len(path) - 1} steps")
        rc = np.array([divmod(s, 12) for s in path], dtype=float)
        b.plot(rc[:, 1] + 0.08 * (2 * i - 1), rc[:, 0], color=color, lw=3, label=name)
    a.set(title=f"Reward during training (ε = 0.1, {n} seeds)", xlabel="episode", ylabel="reward per episode", ylim=(-100, 0))
    a.legend(loc="lower right")
    b.add_patch(plt.Rectangle((0.5, 2.5), 10, 1, color="#d9d9d9", lw=0))
    b.text(5.5, 3, "cliff: −100, back to start", ha="center", va="center")
    b.text(-0.32, 3.36, "start", ha="center", fontsize=9); b.text(11.2, 3.36, "goal", ha="center", fontsize=9)
    b.set(title="Greedy path after training", xlim=(-0.5, 11.5), ylim=(3.5, -0.5),
          xticks=np.arange(-0.5, 12), yticks=np.arange(-0.5, 4), xticklabels=[], yticklabels=[], aspect="equal")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2)
    save(fig, "05-cliff-walking.png")


def standard_error():
    n = np.logspace(1, 4, 200)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(n, 100 * np.sqrt(0.74 * 0.26 / n), color=BLUE)
    for k in (100, 1000, 10_000):
        e = 100 * math.sqrt(0.74 * 0.26 / k)
        ax.plot(k, e, "o", ms=8, color=BLUE)
        ax.annotate(f"±{e:.1f} points", (k, e), (0, 10), textcoords="offset points", ha="center")
    ax.set(xscale="log", title="Noise of a measured success rate (true rate 74%)",
           xlabel="evaluation episodes (log scale)", ylabel="standard error (points)", ylim=(0, 15))
    save(fig, "06-standard-error.png")


def tiles():
    lo, hi, p = np.array([-1.2, -0.07]), np.array([0.6, 0.07]), np.array([-0.5, 0.02])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    w = (hi - lo) / 12
    cell = np.floor((p - lo) / w)
    a.add_patch(plt.Rectangle(lo + cell * w, *w, color=BLUE, alpha=0.35, lw=0))
    a.set_xticks(np.linspace(lo[0], hi[0], 13)); a.set_yticks(np.linspace(lo[1], hi[1], 13))
    a.set(title=f"One 12 × 12 grid: one active cell {tuple(int(i) for i in cell)}")
    n, w = 4, (hi - lo) / 6
    for i, color in enumerate((BLUE, ORANGE, AQUA, "#6a4ce2")):
        off = -(np.array([1, 3]) * i % n) / n * w
        for k in range(8):
            b.plot([lo[0] + off[0] + k * w[0]] * 2, [lo[1] + off[1], hi[1] + off[1] + w[1]], color=color, lw=0.8, alpha=0.5)
            b.plot([lo[0] + off[0], hi[0] + off[0] + w[0]], [lo[1] + off[1] + k * w[1]] * 2, color=color, lw=0.8, alpha=0.5)
        t = np.floor((p - lo - off) / w)
        b.add_patch(plt.Rectangle(lo + off + t * w, *w, fill=False, ec=color, lw=2.5))
    b.set(title="4 shifted tilings: 4 active tiles"); b.grid(False)
    for ax in (a, b):
        ax.plot(*p, "o", ms=7, color=INK)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel="position x", ylabel="velocity v")
        ax.tick_params(labelsize=7)
    a.tick_params(axis="x", rotation=60); a.grid(color="#b5b5b5")
    save(fig, "08-grid-vs-tiles.png")


def coverage():
    env, visits = gym.make("MountainCar-v0"), np.zeros((12, 12))
    env.action_space.seed(0)
    lo, hi = env.observation_space.low, env.observation_space.high
    for ep in range(500):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            i, j = np.clip((obs - lo) / (hi - lo) * 12, 0, 11).astype(int)
            visits[i, j] += 1
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            done = term or trunc
    print(f"coverage: {np.count_nonzero(visits)} of 144 cells visited, "
          f"top 6 cells hold {np.sort(visits.ravel())[-6:].sum() / visits.sum():.0%} of the visits")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    im = ax.imshow(np.where(visits > 0, np.log10(np.maximum(visits, 1)), np.nan).T, origin="lower", cmap=BLUES,
                   extent=(-1.2, 0.6, -0.07, 0.07), aspect="auto", vmin=-0.5)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1.2); ax.text(0.485, 0.06, "flag", ha="right", color=MUTED)
    bar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4]); bar.ax.set_yticklabels(["1", "10", "100", "1k", "10k"])
    bar.set_label("visits (log scale)"); bar.outline.set_visible(False)
    ax.set(title="Cells visited by a random agent (500 episodes)", xlabel="position x", ylabel="velocity v"); ax.grid(False)
    save(fig, "08-random-coverage.png")


def potential():
    x, v = np.meshgrid(np.linspace(-1.2, 0.6, 300), np.linspace(-0.07, 0.07, 300))
    E = 0.5 * v ** 2 + 0.0025 / 3 * np.sin(3 * x)
    lo, hi = -0.0025 / 3, 0.0025 / 3 + 0.5 * 0.07 ** 2
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    im = ax.contourf(x, v, (E - hi) / (hi - lo), levels=14, cmap=BLUES)
    ax.plot(*PUMP.T, color=ORANGE, label="energy-pumping run")
    ax.plot(-0.5, 0, "o", color=INK, ms=7)
    ax.axvline(0.5, color=INK, ls="--", lw=1.2); ax.text(0.485, -0.064, "flag", ha="right")
    bar = fig.colorbar(im, ax=ax); bar.set_label("potential Φ / c"); bar.outline.set_visible(False)
    ax.set(title="Energy potential: higher (darker) = closer to escaping", xlabel="position x", ylabel="velocity v")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14)); ax.grid(False)
    save(fig, "09d-energy-potential.png")


if __name__ == "__main__":
    for f in (hill_force, phase, gamma_horizon, value_iteration_spread, td_error, standard_error, tiles, coverage, potential):
        f()
    with ProcessPoolExecutor(8) as pool:
        cliff(pool)
        lake_curves(pool)
