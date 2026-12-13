"""Tabular Q-learning on MountainCar-v0 (reference: Chavali et al., MysuruCon 2022).

Run (paper baseline, 500 episodes, seed 42):
    python q_learning.py
Change one knob at a time, e.g.:
    python q_learning.py --alpha 0.05 --out results/alpha_0.05_seed42.csv

Output: one CSV per run, one row per episode
(episode, reward, steps, reached_goal, epsilon).
"""
import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

# Observation bounds of MountainCar-v0 (also stated in the paper, section IV.C).
POS_MIN, POS_MAX = -1.2, 0.6
VEL_MIN, VEL_MAX = -0.07, 0.07
LOW = np.array([POS_MIN, VEL_MIN])
HIGH = np.array([POS_MAX, VEL_MAX])


# ---------------------------------------------------------------- discretization
def discretize(obs, n_bins):
    """Map a continuous state (pos, vel) to a cell index (i, j).

    Each dimension is cut into n_bins equal-width intervals:
      ratio = (x - low) / (high - low)   -> in [0, 1]
      index = floor(ratio * n_bins)      -> in [0, n_bins]
    The upper bound itself (ratio = 1) would give index n_bins, which is out of
    range for the table, so we clip to n_bins - 1.
    Returns a tuple so it can index the Q-table directly: Q[i, j] or Q[(i, j, a)].
    """
    ratio = (np.asarray(obs, dtype=np.float64) - LOW) / (HIGH - LOW)
    idx = np.floor(ratio * n_bins).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)
    return int(idx[0]), int(idx[1])


def check_discretize():
    """The 3 hand checks (12 bins). Runs at start-up; crashes loudly if wrong."""
    assert discretize([-1.2, -0.07], 12) == (0, 0)    # low bound
    assert discretize([0.6, 0.07], 12) == (11, 11)    # high bound (clip needed)
    assert discretize([-0.5, 0.02], 12) == (4, 7)     # middle, not on an edge


# ---------------------------------------------------------------- policy
def epsilon_greedy(Q, s, eps, rng):
    """With probability eps pick a random action, otherwise a greedy one.

    Ties are broken at random. This matters with a zero-initialised table:
    np.argmax would always return action 0 ("push left") when all values are
    equal, which biases the agent instead of letting it try every action.
    """
    n_actions = Q.shape[-1]
    if rng.random() < eps:
        return int(rng.integers(n_actions))
    q = Q[s]
    best = np.flatnonzero(q == q.max())
    return int(rng.choice(best))
# ---------------------------------------------------------------- training
def train(n_bins, alpha, gamma, eps_start, eps_min, eps_decay, n_episodes, seed):
    env = gym.make("MountainCar-v0")
    # One seeded generator for all of OUR randomness (exploration, tie-breaks).
    # The environment's start states are seeded separately by reset(seed=...).
    rng = np.random.default_rng(seed)
    # Q[i, j, a]. Zeros are OPTIMISTIC here: every reward is -1, so every true
    # Q-value is negative. An action that has been tried drops below 0, so the
    # greedy choice prefers untried actions -> systematic exploration even
    # when eps is small (paper's baseline eps = 0.01).
    Q = np.zeros((n_bins, n_bins, env.action_space.n))

    eps = eps_start
    log = []
    for ep in range(1, n_episodes + 1):
        # Seed the env once (first episode); later resets continue its RNG,
        # so starts differ between episodes but the whole run is reproducible.
        obs, _ = env.reset(seed=seed) if ep == 1 else env.reset()
        s = discretize(obs, n_bins)
        total, steps, done, terminated = 0.0, 0, False, False
        while not done:
            a = epsilon_greedy(Q, s, eps, rng)
            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretize(obs2, n_bins)
            # Terminal handling:
            # - terminated = the car reached the flag: a real end of the MDP,
            #   no future reward, so NO bootstrap.
            # - truncated = the 200-step time limit: the MDP did not end, the
            #   state s2 still has a future, so we DO bootstrap. Treating it as
            #   terminal would teach the agent that some states are worth 0.
            if terminated:
                target = r
            else:
                target = r + gamma * np.max(Q[s2])

            # Q-learning update: move Q(s,a) a step alpha toward the target.
            Q[s + (a,)] += alpha * (target - Q[s + (a,)])

            s = s2
            total += r
            steps += 1
            done = terminated or truncated

        log.append((ep, total, steps, int(terminated), eps))
        # Multiplicative epsilon decay per episode. eps_decay = 1.0 keeps eps
        # constant. NOTE: the paper's "decay = 100 / 10" is not defined in the
        # paper (see notes.md, UNCLEAR), so this is our own documented choice.
        eps = max(eps_min, eps * eps_decay)
    env.close()
    return Q, log
def save_csv(log, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward", "steps", "reached_goal", "epsilon"])
        w.writerows(log)
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bins", type=int, default=12, help="bins per dimension (paper: 12)")
    p.add_argument("--alpha", type=float, default=0.008, help="learning rate (paper: 0.008)")
    p.add_argument("--gamma", type=float, default=0.99, help="discount (paper: 0.99)")
    p.add_argument("--eps", type=float, default=0.01, help="initial epsilon (paper: 0.01)")
    p.add_argument("--eps-min", type=float, default=0.01, help="epsilon floor")
    p.add_argument("--eps-decay", type=float, default=1.0,
                   help="epsilon multiplier per episode (1.0 = constant)")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="CSV path (default: results/<auto name>.csv)")
    args = p.parse_args()
    check_discretize()
    _, log = train(args.bins, args.alpha, args.gamma, args.eps, args.eps_min,
                   args.eps_decay, args.episodes, args.seed)
    out = args.out or (f"results/bins{args.bins}_a{args.alpha}_g{args.gamma}"
                       f"_eps{args.eps}_seed{args.seed}.csv")
    save_csv(log, out)
    rewards = np.array([row[1] for row in log])
    goals = sum(row[3] for row in log)
    last = rewards[-100:]
    print(f"saved {out}")
    print(f"episodes: {len(rewards)}, reached goal: {goals} times")
    print(f"mean reward, last {len(last)} episodes: {last.mean():.1f}  (best episode: {rewards.max():.0f})")
if __name__ == "__main__":
    main()