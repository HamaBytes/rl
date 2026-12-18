"""Chapter 18: two small RL problems of an IoT node. Units are illustrative, not a datasheet.

Run: python iot_node.py      (numpy only, one process)
"""
import numpy as np

# ------------------------------------------------ 1. which radio channel? (bandit)
BEFORE = np.array([0.55, 0.70, 0.90, 0.60])      # delivery probability of each channel
AFTER = np.array([0.55, 0.70, 0.30, 0.60])       # channel 2 gets jammed halfway


def bandit(method, messages=4000, seed=0):
    """Returns 1/0 per message: acknowledged or not."""
    rng, acks = np.random.default_rng(seed), np.zeros(messages)
    Q = np.full(4, 1.0 if method == "constant step, start at 1" else 0.0)
    n = np.zeros(4)
    for t in range(messages):
        p = BEFORE if t < messages // 2 else AFTER
        if method == "random":
            a = int(rng.integers(4))
        elif method == "ucb1":
            a = int(n.argmin()) if n.min() == 0 else int(np.argmax(Q + np.sqrt(2 * np.log(t + 1) / n)))
        else:
            a = int(rng.integers(4)) if rng.random() < 0.05 else int(np.argmax(Q))
        acks[t] = rng.random() < p[a]
        n[a] += 1
        step = 0.05 if method.startswith("constant step") else 1 / n[a]
        Q[a] += step * (acks[t] - Q[a])
    return acks


# ------------------------------------------------ 2. how often to measure? (solar node)
RATES = np.array([1, 4, 12, 60])                 # measurements per hour
CAPACITY, BASE, PER_SAMPLE = 100.0, 0.5, 0.1     # energy units; BASE is paid every hour
SUN = np.clip(np.sin((np.arange(24) - 6) / 12 * np.pi), 0, None)      # sunrise 6 h, sunset 18 h


def hour(battery, t, rate, sky):
    """One hour. Returns the new battery level, measurements made, and whether the node died."""
    need = BASE + PER_SAMPLE * rate
    battery = min(battery + 12 * sky * SUN[t], CAPACITY)
    if battery < need:
        return 0.0, 0, True
    return battery - need, rate, False


def reward(rate, dead):
    return -5.0 if dead else np.log(rate + 1)    # diminishing value of extra measurements


def state(battery, t, clock):
    return min(int(battery / 10), 9), t if clock else 0


def train(clock=True, days=3000, alpha=0.1, gamma=0.98, start=0.0, seed=0):
    rng, Q = np.random.default_rng(seed), np.full((10, 24, 4), start)
    battery = 50.0
    for day in range(days):
        eps, sky = max(0.05, 1 - day / (0.6 * days)), rng.uniform(0.1, 1.0)
        for t in range(24):
            s = state(battery, t, clock)
            a = int(rng.integers(4)) if rng.random() < eps else int(Q[s].argmax())
            battery, made, dead = hour(battery, t, RATES[a], sky)
            s2 = state(battery, (t + 1) % 24, clock)
            Q[s][a] += alpha * (reward(made, dead) + gamma * Q[s2].max() - Q[s][a])
    return Q


def test(policy, days=1000, seed=10_000):
    """Same weather for every policy. Returns reward/hour, measurements/day, % dead hours."""
    rng, battery, out = np.random.default_rng(seed), 50.0, []
    for _ in range(days):
        sky = rng.uniform(0.1, 1.0)
        for t in range(24):
            battery, made, dead = hour(battery, t, RATES[policy(battery, t)], sky)
            out.append((reward(made, dead), made, dead))
    r, made, dead = np.mean(out, axis=0)
    return r, made * 24, 100 * dead


if __name__ == "__main__":
    for m in ("random", "sample average", "constant step", "constant step, start at 1", "ucb1"):
        a = np.mean([bandit(m, seed=s) for s in range(200)], axis=0)
        print(f"bandit {m:26s} delivered: first half {a[:2000].mean():.1%}, second half {a[2000:].mean():.1%}")
    show = lambda name, r: print(f"node {name:36s} reward/h {r[0]:.2f}  measurements/day {r[1]:6.0f}  dead hours {r[2]:.1f}%")
    for i, rate in enumerate(RATES):
        show(f"fixed {rate}/h", test(lambda b, t: i))
    show("battery thresholds", test(lambda b, t: 0 if b < 15 else 1 if b < 40 else 2 if b < 80 else 3))
    for clock in (False, True):
        for days, start in ((3000, 0.0), (3000, 150.0), (20_000, 150.0)):
            runs = []
            for s in range(5):
                Q = train(clock, days, start=start, seed=s)
                runs.append(test(lambda b, t: int(Q[state(b, t, clock)].argmax())))
            show(f"Q clock={clock} {days} days, start {start:.0f}", np.mean(runs, axis=0))
            print("     reward/h per seed", np.round([r[0] for r in runs], 2), flush=True)
