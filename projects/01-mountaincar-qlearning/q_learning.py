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


def discretize(state: np.ndarray) -> tuple[int, int]:
    pos, vel = state
    frac = (pos - low[0]) / (high[0] - low[0])
    pos_idx = int(np.clip(np.floor(frac * N_BIN[0]), 0, N_BIN[0] - 1))
    frac = (vel - low[1]) / (high[1] - low[1])
    vel_idx = int(np.clip(np.floor(frac * N_BIN[1]), 0, N_BIN[1] - 1))
    return (pos_idx, vel_idx)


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


def train(n_episodes: int ,alpha,gamma,eps,seed) -> tuple[np.ndarray, list[float]] :
    rewards = []
    env = gym.make("MountainCar-v0")
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_BIN[0], N_BIN[1], N_ACTIONS))
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        s = discretize(obs)
        total_reward = 0
        done = False
        while not done:
            a = epsilon_greedy(Q, s, eps, rng)
            obs2, r, terminated, truncated, _ = env.step(a)
            s2 = discretize(obs2)
            q_update(Q, s, a, r, s2, terminated, alpha, gamma)
            s = s2
            total_reward += r
            done = truncated or terminated
        rewards.append(total_reward)
    return Q, rewards


if __name__ == "__main__":
    # Checks
    assert discretize(np.array([-1.2, -0.07])) == (0, 0)
    assert discretize(np.array([0.6, 0.07])) == (11, 11)
    assert discretize(np.array([-0.5, 0.02])) == (4, 7)
    rng = np.random.default_rng(SEED)
    Q0 = np.zeros((*N_BIN, N_ACTIONS))
    counts = np.bincount([epsilon_greedy(Q0, (4, 7), 0, rng) for _ in range(10_000)], minlength=N_ACTIONS)
    assert np.all(np.abs(counts / 10_000 - 1 / 3) < 0.03)
    Q2 = np.zeros((12, 12, 3))
    Q2[0, 0, 1] = -20
    Q2[1, 1] = -15
    q_update(Q2, (0, 0), 1, -1, (1, 1), False, 0.1, 0.99)
    assert abs(Q2[0, 0, 1] - (-19.585)) < 1e-9, Q2[0, 0, 1]
    Q3 = np.zeros((12, 12, 3))
    Q3[0, 0, 1] = -10
    q_update(Q3, (0, 0), 1, -1, (1, 1), True, 0.5, 0.99)
    assert abs(Q3[0, 0, 1] - (-5.5)) < 1e-9, Q3[0, 0, 1]
    print("checks passed, action counts:", counts)
    Q, rewards = train(N_EPISODES, ALPHA, GAMMA, EPS, SEED)
    print("last 100 mean:", np.mean(rewards[-100:]))