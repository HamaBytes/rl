"""Chapters 16 and 19: a motor axis. Q-learning against a PD controller, with delay and end stops.

Run: python servo.py      (numpy only, one process)
"""
import itertools

import numpy as np

DT, PUSH, FRICTION = 0.05, 2.0, 0.5      # s, acceleration of full power, viscous friction
N, STEPS = 15, 80                        # bins per variable, steps per episode (4 s)
STOP = 1.0                               # mechanical end stops at x = -1 and x = +1


def step(x, v, u):
    """One control period. Returns x, v and whether the axis hit an end stop."""
    v += DT * (PUSH * u - FRICTION * v)
    x += DT * v
    if abs(x) >= STOP:
        return np.sign(x) * STOP, 0.0, True
    return x, v, False


def cell(x, v):
    i = min(max(int((x + 1) / 2 * N), 0), N - 1)
    j = min(max(int((v + 1.5) / 3 * N), 0), N - 1)
    return i, j


def cost(x, v, u):
    return x * x + 0.05 * v * v + 0.01 * u * u


def predict(x, v, pipe):
    """Where the axis will be when a command sent now takes effect (needs a model)."""
    for a in pipe:
        x, v, _ = step(x, v, a - 1)
    return x, v


def observe(x, v, pipe, state):
    """state: "now", "pipe" (add the waiting commands) or "predicted"."""
    if state == "predicted":
        return cell(*predict(x, v, pipe))
    return cell(x, v) + (tuple(pipe) if state == "pipe" else ())


def brake_shield(x, v, u, limit=0.95):
    """Replace u when the braking distance no longer fits before the end stop."""
    x2, v2, _ = step(x, v, u)
    if abs(x2 + v2 * abs(v2) / (2 * PUSH)) > limit and x2 * v2 > 0:
        return -int(np.sign(v2))
    return u


def train(delay=0, state="now", shield=False, episodes=4000, alpha=0.1, gamma=0.97, seed=0):
    """Q-learning. Zeros are optimistic here: every reward is negative."""
    rng = np.random.default_rng(seed)
    shape = (N, N) + ((3,) * delay if state == "pipe" else ()) + (3,)
    Q, hits = np.zeros(shape), 0
    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes))
        x, v, pipe = rng.uniform(-0.8, 0.8), 0.0, [1] * delay     # 1 = zero power
        s = observe(x, v, pipe, state)
        for _ in range(STEPS):
            a = int(rng.integers(3)) if rng.random() < eps else int(Q[s].argmax())
            pipe.append(a)
            u = pipe.pop(0) - 1                                   # the oldest command acts now
            if shield:
                u = brake_shield(x, v, u)
            r = -cost(x, v, u)
            x, v, hit = step(x, v, u)
            hits += hit
            s2 = observe(x, v, pipe, state)
            Q[s + (a,)] += alpha * (r + gamma * Q[s2].max() - Q[s + (a,)])   # never terminated
            s = s2
    return Q, hits


def q_policy(Q, state="now"):
    return lambda x, v, pipe: int(Q[observe(x, v, pipe, state)].argmax()) - 1


def pd_policy(kp, kd):
    return lambda x, v, pipe: min(max(-kp * x - kd * v, -1.0), 1.0)


def test(policy, delay=0, episodes=100):
    """Mean cost of an episode over fixed start positions."""
    total = 0.0
    for x in np.linspace(-0.8, 0.8, episodes):
        v, pipe = 0.0, [1] * delay
        for _ in range(STEPS):
            pipe.append(policy(x, v, pipe) + 1)
            u = pipe.pop(0) - 1
            total += cost(x, v, u)
            x, v, _ = step(x, v, u)
    return total / episodes


def tune_pd(delay):
    grid = itertools.product((0.5, 1, 2, 4, 8), (0.25, 0.5, 1, 2, 4))
    return min((test(pd_policy(*g), delay, 20), g) for g in grid)[1]


if __name__ == "__main__":
    print("power off:", round(test(lambda x, v, pipe: 0), 2))
    pd0 = tune_pd(0)
    for d in (0, 2, 4):
        best = tune_pd(d)
        print(f"delay {d}: PD tuned without delay {test(pd_policy(*pd0), d):.2f},"
              f" PD tuned with this delay {best} {test(pd_policy(*best), d):.2f}")
        for state in ("now", "pipe", "predicted") if d else ("now",):
            for episodes in (4000, 16_000):
                runs = [test(q_policy(train(d, state, episodes=episodes, seed=s)[0], state), d) for s in range(5)]
                print(f"   Q-learning, state={state:9s} {episodes:6d} episodes: "
                      f"{np.mean(runs):.2f} +- {np.std(runs, ddof=1):.2f}", flush=True)
    for shield in (False, True):
        out = [train(shield=shield, seed=s) for s in range(5)]
        print(f"shield={shield}: end-stop hits in training {[h for _, h in out]},",
              f"test cost {np.mean([test(q_policy(Q)) for Q, _ in out]):.2f}")
