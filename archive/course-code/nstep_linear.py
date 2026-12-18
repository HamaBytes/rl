"""Chapter 10: n-step TD on a random walk, and linear semi-gradient SARSA."""
import gymnasium as gym
import numpy as np


def random_walk_nstep(n, alpha, episodes=10, n_states=19, seed=0):
    """n-step TD prediction. Ends: -1 (left), +1 (right). Returns the mean RMS error."""
    rng = np.random.default_rng(seed)
    true = np.arange(-n_states - 1, n_states + 2, 2)[1:-1] / (n_states + 1)
    V, errors = np.zeros(n_states + 2), []           # cells 0 and n+1 are terminal
    for _ in range(episodes):
        states, rewards = [(n_states + 1) // 2], [0.0]
        while 0 < states[-1] < n_states + 1:
            s = states[-1] + rng.choice([-1, 1])
            states.append(s)
            rewards.append(float(s == n_states + 1) - float(s == 0))
            t = len(states) - 1 - n                  # the state that is n steps old
            if t >= 0:                               # gamma = 1
                G = sum(rewards[t + 1:t + n + 1]) + V[states[t + n]]
                V[states[t]] += alpha * (G - V[states[t]])
        T = len(states) - 1
        for t in range(max(0, T - n + 1), T):        # last states: fewer than n rewards left
            V[states[t]] += alpha * (sum(rewards[t + 1:]) - V[states[t]])
        errors.append(np.sqrt(np.mean((V[1:-1] - true) ** 2)))
    return np.mean(errors)


def features(obs):
    """Bias, scaled state, and all products of two state values."""
    x = np.asarray(obs) / np.array([2.4, 3.0, 0.21, 3.0])
    return np.concatenate([[1.0], x, np.outer(x, x)[np.triu_indices(4)]])


def linear_sarsa(episodes=1000, alpha=0.01, gamma=0.99, seed=0):
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(seed)
    W, lengths = np.zeros((2, 15)), []

    def act(phi, eps):
        return int(rng.integers(2)) if rng.random() < eps else int(np.argmax(W @ phi))

    for ep in range(episodes):
        eps = max(0.02, 0.995 ** ep)
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        phi, done, steps = features(obs), False, 0
        a = act(phi, eps)
        while not done:
            obs, r, terminated, truncated, _ = env.step(a)
            phi2 = features(obs)
            a2 = act(phi2, eps)
            target = r + gamma * (W[a2] @ phi2) * (not terminated)
            W[a] += alpha * (target - W[a] @ phi) * phi      # the gradient is phi itself
            phi, a, steps, done = phi2, a2, steps + 1, terminated or truncated
        lengths.append(steps)
    return W, lengths


if __name__ == "__main__":
    for n in (1, 2, 4, 8, 16):
        best = min((np.mean([random_walk_nstep(n, a, seed=s) for s in range(50)]), a)
                   for a in np.arange(0.05, 1.01, 0.05))
        print(f"n={n:2d}  best RMS error {best[0]:.3f} at alpha={best[1]:.2f}")
    for seed in range(3):
        _, lengths = linear_sarsa(seed=seed)
        print(f"linear SARSA seed {seed}: first 100 = {np.mean(lengths[:100]):.0f} steps, "
              f"last 100 = {np.mean(lengths[-100:]):.0f} steps")
