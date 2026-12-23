from pathlib import Path

import gymnasium as gym
import numpy as np

# Settings
N_BIN = (12, 12)
N_ACTIONS = 3
ALPHA = 0.1
GAMMA = 0.99
EPS = 0.01
SEED = 42
N_EPISODES = 5_000

# State limits: [position, velocity]
low = np.array([-1.2, -0.07])
high = np.array([0.6, 0.07])


def discretize(state: np.ndarray, n_bins: tuple[int, int] = N_BIN) -> tuple[int, int]:
    pos, vel = state
    frac = (pos - low[0]) / (high[0] - low[0])
    pos_idx = int(np.clip(np.floor(frac * n_bins[0]), 0, n_bins[0] - 1))
    frac = (vel - low[1]) / (high[1] - low[1])
    vel_idx = int(np.clip(np.floor(frac * n_bins[1]), 0, n_bins[1] - 1))
    return pos_idx, vel_idx


def q_update(
    Q: np.ndarray,
    state: tuple[int, int],
    action: int,
    r : float,
    state2: tuple[int, int],
    terminated : bool,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
) -> None:
    if terminated:
        Q[state + (action,)]  += alpha *(r - Q[state + (action,)])
    else :
        Q[state + (action,)] += alpha * (r + gamma * np.max(Q[state2])-Q[state + (action,)])


def epsilon_greedy(Q: np.ndarray    , s: tuple[int, int], eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(N_ACTIONS))
    q = Q[s]
    best = np .flatnonzero(q == q.max())
    return int(rng.choice(best))


def train(
    n_episodes: int,
    alpha: float,
    gamma: float,
    eps: float,
    seed: int,
    n_bins: tuple[int, int] = N_BIN,
) -> tuple[np.ndarray, list[float]]:
    rewards = []
    env = gym.make("MountainCar-v0")
    rng = np.random.default_rng(seed)
    Q = np.zeros((*n_bins, N_ACTIONS))
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        s = discretize(obs, n_bins)
        total_reward = 0
        done = False
        while not done:
            a = epsilon_greedy(Q, s, eps, rng)
            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretize(obs2, n_bins)
            q_update(Q, s, a, r, s2, terminated, alpha, gamma)
            s = s2
            total_reward += r
            done = truncated or terminated
        rewards.append(total_reward)
    return Q, rewards
def evaluate(Q: np.ndarray, n_bins: tuple[int, int], start_seeds) -> tuple[float, float]:
    env = gym.make("MountainCar-v0")
    rng = np.random.default_rng(0)
    returns = []
    successes = 0
    for seed in start_seeds:
        obs, _ = env.reset(seed=seed)
        s = discretize(obs, n_bins)
        total = 0.0
        done = False
        terminated = False
        while not done:
            a = epsilon_greedy(Q, s, 0.0, rng)
            obs, r, terminated, truncated, _ = env.step(a)
            total += r
            s = discretize(obs, n_bins)
            done = terminated or truncated
        returns.append(total)
        successes += int(terminated)
    env.close()
    return float(np.mean(returns)), successes / len(start_seeds)
def schedule(ep: int, decay: float, floor: float) -> float:


if __name__ == "__main__":
    # Checks
    assert discretize(np.array([-1.2, -0.07])) == (0, 0)
    assert discretize(np.array([0.6, 0.07])) == (11, 11)
    assert discretize(np.array([-0.5, 0.02])) == (4, 7)
    assert discretize(np.array([0.6, 0.07]), (20, 20)) == (19, 19)
    rng = np.random.default_rng(SEED)
    Q0 = np.zeros((*N_BIN, N_ACTIONS))
    counts = np.bincount([epsilon_greedy(Q0, (4, 7), 0, rng) for _ in range(10_000)], minlength=N_ACTIONS)
    assert np.all(  np.abs(counts / 10_000 - 1 / 3) < 0.03)
    Q2 = np.zeros((*N_BIN, N_ACTIONS))
    Q2[0, 0, 1] = -20
    Q2[1, 1] = -15
    q_update(Q2, (0, 0), 1, -1, (1, 1), False, 0.1, 0.99)
    assert abs(Q2[0, 0, 1] - (-19.585)) < 1e-9, Q2[0, 0, 1]
    Q3 = np.zeros((*N_BIN, N_ACTIONS))
    Q3[0, 0, 1] = -10
    q_update(Q3, (0, 0), 1, -1, (1, 1), True, 0.5, 0.99)
    assert abs(Q3[0, 0, 1] - (-5.5)) < 1e-9, Q3[0, 0, 1]
    print("checks passed, action counts:", counts)
    Q, rewards = train(N_EPISODES, ALPHA, GAMMA, EPS, SEED)
    print("last 100 mean:", np.mean(rewards[-100:]))
    name = f"bins{N_BIN[0]}_a{ALPHA}_g{GAMMA}_eps{EPS}_seed{SEED}"
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    np.save(out / f"{name}_Q.npy", Q)
    np.savetxt(out / f"{name}.csv", rewards, delimiter=",", header="reward", comments="")
    print("saving done!!!")
    Q = np.load("results/bins12_a0.1_g0.99_eps0.01_seed42_Q.npy")
    print(evaluate(Q, (12, 12), range(10_000, 10_100)))
