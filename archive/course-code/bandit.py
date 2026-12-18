"""Chapter 01: 4-channel bandit with random tie-break, stationary rates.

Run: python bandit.py      (numpy only, one process)
"""
import numpy as np

RATES = np.array([0.55, 0.70, 0.90, 0.60])
EPS = STEP = 0.05


def run(method, start=0.0, messages=2000, seed=0):
    """Share of delivered messages in one run."""
    rng = np.random.default_rng(seed)
    Q, n, delivered = np.full(4, start), np.zeros(4), 0
    for t in range(1, messages + 1):
        if method == "random" or (method != "ucb" and rng.random() < EPS):
            a = rng.integers(4)
        else:
            score = Q
            if method == "ucb":     # an untried channel comes first
                score = np.where(n == 0, np.inf, Q + np.sqrt(2 * np.log(t) / np.maximum(n, 1)))
            a = rng.choice(np.flatnonzero(score == score.max()))
        r = rng.random() < RATES[a]
        n[a] += 1
        Q[a] += (STEP if method == "constant" else 1 / n[a]) * (r - Q[a])
        delivered += r
    return delivered / messages


if __name__ == "__main__":
    for method, start in (("random", 0.0), ("average", 0.0), ("ucb", 0.0), ("constant", 0.0), ("constant", 1.0)):
        x = np.array([run(method, start, seed=s) for s in range(200)])
        print(f"{method:9s} start {start:.0f}: {x.mean():.1%}  std between runs {x.std(ddof=1):.1%}  "
              f"standard error {x.std(ddof=1) / np.sqrt(len(x)):.2%}")
