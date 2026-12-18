"""Figures 11-dqn-seeds, 13-ppo-clip, 14-randomization, 16-delay, 18-bandit. Numpy only.

Tables below are saved outputs of dqn.py, sim_to_real.py and servo.py.
"""
import numpy as np

from figures import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET, plt, save
from iot_node import bandit

dqn = [[132, 290, 217, 190, 155, 132, 126, 130, 137, 170, 123, 112, 152, 168, 129, 150, 158, 194, 267, 500],
       [17, 198, 209, 103, 98, 97, 102, 118, 174, 500, 118, 149, 77, 162, 497, 94, 124, 259, 175, 292],
       [31, 167, 128, 119, 135, 160, 108, 96, 89, 88, 56, 64, 16, 91, 99, 79, 98, 93, 102, 97]]
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, (c, color) in enumerate(zip(dqn, (BLUE, ORANGE, AQUA))):
    ax.plot(np.arange(1, 21) * 2.5, c, color=color, label=f"seed {i}")
ax.set(title="DQN on CartPole: same program, three seeds", xlabel="training steps (thousands)",
       ylabel="greedy test return", ylim=(0, 530))
ax.legend(loc="upper left")
save(fig, "11-dqn-seeds.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
r = np.linspace(0.4, 1.8, 281)
for ax, A, name in zip(axes, (1, -1), ("Good action (A = +1)", "Bad action (A = −1)")):
    ax.plot(r, r * A, color=MUTED, ls="--", lw=1.5, label="without clip")
    ax.plot(r, np.minimum(r * A, r.clip(0.8, 1.2) * A), color=BLUE, lw=2.5, label="PPO objective")
    ax.plot(1, A, "o", color=INK)
    ax.set(title=name, xlabel="ratio: new probability / old probability")
axes[0].set_ylabel("objective (higher is better)")
axes[0].legend(loc="upper left")
save(fig, "13-ppo-clip.png")

scales = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
fixed = [[-88, -93, -143, -185, -594, -802], [-87, -97, -140, -183, -421, -818], [-83, -93, -139, -182, -504, -887],
         [-96, -97, -139, -298, -544, -790], [-88, -95, -144, -318, -868, -978]]
rand = [[-83, -92, -140, -243, -798, -909], [-92, -93, -144, -188, -256, -653], [-80, -90, -146, -203, -571, -794],
        [-81, -96, -143, -192, -640, -849], [-63, -91, -144, -188, -572, -852]]
print("fixed", np.mean(fixed, 0), "randomized", np.mean(rand, 0))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.axvspan(0.6, 1.4, color="#f2f2f2", lw=0)
ax.text(1.0, -950, "range used for randomized training", ha="center", color=MUTED)
for runs, color, name in ((fixed, ORANGE, "nominal training"), (rand, BLUE, "randomized training")):
    ax.fill_between(scales, np.min(runs, 0), np.max(runs, 0), color=color, alpha=0.15, lw=0)
    ax.plot(scales, np.mean(runs, 0), color=color, marker="o", label=name)
ax.set(title="SAC on Pendulum, 5 seeds (line = mean, band = min to max)", xlabel="scale of mass and length", ylabel="test return")
ax.legend(loc="lower left", bbox_to_anchor=(0, 0.12))
save(fig, "14-randomization.png")

fig, ax = plt.subplots(figsize=(7.5, 4))
ms = np.array([0, 100, 200])
for name, y, e, color, dx in (("PD, tuned for this delay", [2.29, 2.67, 3.28], None, INK, 0),
                              ("Q-learning, predicted state", [2.46, 2.98, 3.70], [.06, .15, .22], BLUE, -2),
                              ("Q-learning, state (x, v)", [2.46, 3.71, 9.34], [.06, .50, 4.82], ORANGE, 2),
                              ("Q-learning, waiting commands added", [2.46, 5.65, 22.39], [.06, 1.41, 2.04], VIOLET, 0)):
    ax.errorbar(ms + dx, y, yerr=e, color=color, marker="o", capsize=4, label=name)
ax.axhline(17.41, color=MUTED, ls="--", lw=1.2)
ax.text(2, 17.8, "power off", color=MUTED)
ax.set(title="Motor axis: cost against delay (lower is better)", xlabel="delay (ms)", ylabel="cost per episode",
       xticks=ms, ylim=(0, 26))
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.64))
save(fig, "16-delay.png")

fig, ax = plt.subplots(figsize=(7.5, 3.9))
for m, name, color in (("constant step, start at 1", "constant step, start at 1", BLUE), ("ucb1", "UCB", AQUA),
                       ("sample average", "average of all history", ORANGE), ("random", "random", MUTED)):
    c = np.mean([bandit(m, seed=s) for s in range(200)], axis=0)
    ax.plot(np.arange(100, 4001), 100 * np.convolve(c, np.ones(100) / 100, "valid"), color=color, label=name)
ax.axvline(2000, color=INK, ls="--", lw=1.2)
ax.text(2030, 93, "best channel jammed")
ax.set(title="Messages delivered, mean of 200 runs", xlabel="message", ylabel="delivered (%, last 100)", ylim=(20, 100))
ax.legend(loc="lower left")
save(fig, "18-bandit.png")
