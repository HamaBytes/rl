"""Chapter 21: three toy security problems, defence side. All numbers are illustrative.

Run: python cyber.py      (numpy only, one process)
"""
import numpy as np

CHANNELS, GOOD, JAMMED = 4, 0.9, 0.1     # delivery rate of a free and of a jammed channel


# ------------------------------------------------ 1. a jammer that reacts
def defend(strategy, jammer, messages=4000, seed=0):
    """Share of delivered messages. The jammer blocks one channel per message."""
    rng = np.random.default_rng(seed)
    Q, w, after = np.ones(CHANNELS), np.ones(CHANNELS), np.zeros((CHANNELS, CHANNELS))
    last, delivered = 0, 0
    for t in range(messages):
        # the jammer decides first and never sees the current choice
        if jammer == "static":
            j = 0
        elif jammer == "follows":
            j = last
        elif jammer == "learns":                   # most frequent successor of the last channel
            j = int(after[last].argmax())
        p = np.full(CHANNELS, 1 / CHANNELS)
        if strategy == "fixed":
            a = 0
        elif strategy == "round robin":
            a = (last + 1) % CHANNELS
        elif strategy == "e-greedy":
            a = rng.integers(CHANNELS) if rng.random() < 0.05 else rng.choice(np.flatnonzero(Q == Q.max()))
        elif strategy == "random":
            a = rng.integers(CHANNELS)
        elif strategy == "exp3":
            p = 0.9 * w / w.sum() + 0.1 / CHANNELS
            a = rng.choice(CHANNELS, p=p)
        r = rng.random() < (JAMMED if a == j else GOOD)
        Q[a] += 0.05 * (r - Q[a])
        w[a] *= np.exp(0.1 * r / p[a] / CHANNELS)
        w /= w.max()
        after[last, a] += 1
        last, delivered = int(a), delivered + r
    return delivered / messages


# ------------------------------------------------ 2. false feedback
RATES = np.array([0.55, 0.70, 0.90, 0.60])


def poisoned(p_hide, messages=4000, seed=0):
    """e-greedy with step 1/n. The attacker hides a share of the acknowledgements of channel 2.
    Returns the real delivery rate and the share of messages sent on channel 2."""
    rng = np.random.default_rng(seed)
    Q, n, delivered = np.zeros(4), np.zeros(4), 0
    for _ in range(messages):
        a = rng.integers(4) if rng.random() < 0.05 else rng.choice(np.flatnonzero(Q == Q.max()))
        r = rng.random() < RATES[a]
        seen = r and not (a == 2 and rng.random() < p_hide)
        n[a] += 1
        Q[a] += (seen - Q[a]) / n[a]
        delivered += r
    return delivered / messages, n[2] / messages


# ------------------------------------------------ 3. when to isolate a device
RISK = np.array([0.0, 0.002, 0.01, 0.05, 0.20])    # compromise probability per minute, by suspicion level


def isolate_policy(damage, outage=5.0, gamma=0.99):
    """Value iteration. Returns V and, per level, True where isolating is better than watching."""
    V, last = np.zeros(5), 4
    while True:
        up, down = V[np.minimum(np.arange(5) + 1, last)], V[np.maximum(np.arange(5) - 1, 0)]
        watch = RISK * (-damage + gamma * V[0]) + (1 - RISK) * gamma * (0.3 * up + 0.5 * down + 0.2 * V)
        isolate = np.full(5, -outage + gamma * V[0])
        new = np.maximum(watch, isolate)
        if np.abs(new - V).max() < 1e-10:
            return new, isolate > watch + 1e-9
        V = new


if __name__ == "__main__":
    for s in ("fixed", "round robin", "e-greedy", "exp3", "random"):
        res = []
        for j in ("static", "follows", "learns"):
            x = np.array([defend(s, j, seed=k) for k in range(50)])
            res.append(f"{j} {x.mean():.1%} (se {x.std(ddof=1) / 50 ** 0.5:.1%})")
        print(f"{s:12s}", "  ".join(res), flush=True)
    for p in (0.0, 0.1, 0.2, 0.25, 0.3, 0.5):
        x = np.array([poisoned(p, seed=k) for k in range(100)])
        print(f"hidden {p:.0%}: delivered {x[:, 0].mean():.1%}, sent on the best channel {x[:, 1].mean():.1%} "
              f"(se {x[:, 1].std(ddof=1) / 10:.1%})", flush=True)
    for damage in (20, 100, 1000):
        V, iso = isolate_policy(damage)
        print(f"damage {damage}: isolate at levels {np.flatnonzero(iso).tolist()}, V = {V.round(2).tolist()}")
