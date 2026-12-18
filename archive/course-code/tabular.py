"""Tabular RL algorithms used in chapters 02 to 06 (FrozenLake, CliffWalking)."""
import numpy as np


# ---------------------------------------------------------------- model-based (02)
def q_from_v(P, V, s, gamma):
    """One-step lookahead: the value of each action in s, if V is right afterwards."""
    return np.array([sum(p * (r + gamma * V[s2] * (not term))
                         for p, s2, r, term in P[s][a]) for a in P[s]])


def policy_evaluation(P, policy, gamma=0.99, theta=1e-10):
    """Value of a deterministic policy (policy[s] = action). Returns V and sweeps."""
    V, sweeps = np.zeros(len(P)), 0
    while True:
        delta, sweeps = 0.0, sweeps + 1
        for s in P:
            new = q_from_v(P, V, s, gamma)[policy[s]]
            delta, V[s] = max(delta, abs(new - V[s])), new
        if delta < theta:
            return V, sweeps


def policy_iteration(P, gamma=0.99):
    policy, rounds = np.zeros(len(P), dtype=int), 0
    while True:
        rounds += 1
        V, _ = policy_evaluation(P, policy, gamma)
        # round() makes equal actions compare equal, so ties cannot flip forever
        new = np.array([np.argmax(q_from_v(P, V, s, gamma).round(8)) for s in P])
        if np.array_equal(new, policy):
            return policy, V, rounds
        policy = new


def value_iteration(P, gamma=0.99, theta=1e-10):
    V, sweeps = np.zeros(len(P)), 0
    while True:
        delta, sweeps = 0.0, sweeps + 1
        for s in P:
            new = q_from_v(P, V, s, gamma).max()
            delta, V[s] = max(delta, abs(new - V[s])), new
        if delta < theta:
            policy = np.array([np.argmax(q_from_v(P, V, s, gamma).round(8)) for s in P])
            return policy, V, sweeps


# ---------------------------------------------------------------- model-free (03-05)
def choose_action(Q, s, epsilon, rng):
    """Epsilon-greedy with random tie-break."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))


def mc_control(env, n_episodes, gamma=0.99, eps_min=0.05, eps_decay=0.9995, seed=0):
    """First-visit Monte Carlo control."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    N, epsilon, returns = np.zeros_like(Q), 1.0, []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        episode, done = [], False
        while not done:
            a = choose_action(Q, s, epsilon, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            episode.append((s, a, r))
            s, done = s2, terminated or truncated
        first = {}
        for t, (s, a, _) in enumerate(episode):
            first.setdefault((s, a), t)
        G = 0.0
        for t in reversed(range(len(episode))):      # backward: G = r + gamma * G
            s, a, r = episode[t]
            G = r + gamma * G
            if first[(s, a)] == t:
                N[s, a] += 1
                Q[s, a] += (G - Q[s, a]) / N[s, a]   # incremental mean
        epsilon = max(eps_min, epsilon * eps_decay)
        returns.append(sum(r for _, _, r in episode))
    return Q, np.array(returns)


def td_control(env, n_episodes, method="q_learning", alpha=0.1, gamma=0.99,
               eps_start=1.0, eps_min=0.05, eps_decay=0.9995, seed=0):
    """Q-learning, SARSA or Expected SARSA: only the target changes."""
    rng = np.random.default_rng(seed)
    nA = env.action_space.n
    Q = np.zeros((env.observation_space.n, nA))
    epsilon, returns = eps_start, []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        a, done, total = choose_action(Q, s, epsilon, rng), False, 0.0
        while not done:
            s2, r, terminated, truncated, _ = env.step(a)
            if method != "sarsa":
                future = Q[s2].max()
                if method == "expected_sarsa":       # greedy share + uniform share
                    future = (1 - epsilon) * future + epsilon * Q[s2].mean()
            else:
                a2 = choose_action(Q, s2, epsilon, rng)
                future = Q[s2, a2]
            target = r + gamma * future * (not terminated)   # no future after a real end
            Q[s, a] += alpha * (target - Q[s, a])
            a = a2 if method == "sarsa" else choose_action(Q, s2, epsilon, rng)
            s, done, total = s2, terminated or truncated, total + r
        epsilon = max(eps_min, epsilon * eps_decay)
        returns.append(total)
    return Q, np.array(returns)


# ---------------------------------------------------------------- evaluation (06)
def evaluate(env, policy, n_episodes=1000, seed=10_000):
    """Greedy test: no exploration, no learning. policy[s] = action."""
    total = 0.0
    for ep in range(n_episodes):
        s, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            s, r, terminated, truncated, _ = env.step(int(policy[s]))
            total += r
            done = terminated or truncated
    return total / n_episodes


def moving_average(x, window=100):
    return np.convolve(x, np.ones(window) / window, mode="valid")


def bootstrap_ci(scores, n_resamples=10_000, seed=0):
    """95% percentile interval for the mean of per-seed scores."""
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(scores, (n_resamples, len(scores))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def permutation_test(a, b, n_shuffles=10_000, seed=0):
    """Two-sided p-value for a difference of means."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng, pooled = np.random.default_rng(seed), np.concatenate([a, b])
    real, hits = abs(a.mean() - b.mean()), 0
    for _ in range(n_shuffles):
        x = rng.permutation(pooled)
        hits += abs(x[:len(a)].mean() - x[len(a):].mean()) >= real - 1e-12
    return (hits + 1) / (n_shuffles + 1)
