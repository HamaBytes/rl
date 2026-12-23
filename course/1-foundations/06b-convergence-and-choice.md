# 06b — Convergence, and which method to choose

> **Question:** when is Q-learning guaranteed to work, and when is SARSA the better choice?
> **You need:** [06](06-sarsa-q-learning.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 3 and 6.
> **New words in this chapter:** maximization bias, Double Q-learning, convergence conditions.

## 1. The cliff: safe or optimal?

Grid of 4 × 12. Every step costs −1. The cliff costs −100 and sends you back to the start. $\varepsilon$ stays at 0.1.

![Training reward and greedy paths of Q-learning and SARSA on CliffWalking](../assets/05-cliff-walking.png)

Measured over 50 seeds, $\alpha = 0.5$, $\gamma = 1$, 500 episodes:

| | Reward per episode while training (last 100) | Greedy path from the averaged table |
|---|---|---|
| Q-learning | −49.2 | 13 steps, along the edge (optimal) |
| SARSA | **−26.3** | 17 steps, along the top (safe) |

**Rule.** Q-learning finds the best path but pays for its exploration. SARSA includes its own random actions in the value, so it stays away from danger.

This reproduces the effect of Sutton & Barto, Example 6.6. If $\varepsilon$ falls gradually to 0, both converge to the optimal path.

## 2. Maximization bias

**Statement.** The maximum of several noisy estimates is too high on average. It picks the luckiest one, not the best one.

**Example.** Three actions are all worth 0. Noisy estimates: −0.3, +0.4, +0.1. The max says **+0.4**; the truth is 0.

Q-learning uses a max in its target, so it has this bias. **Double Q-learning** reduces it with two tables: one chooses the action, the other gives its value.

The same idea returns in Double DQN ([11](../3-beyond-tables/11-dqn.md)) and in the twin critics of SAC ([13](../3-beyond-tables/13-ppo-sac.md)).

**All the sources of bias you have met:**

| Source | Chapter | Does it disappear with more data? |
|---|---|---|
| starting values | [01](01-bandits.md) | yes, after enough visits to each pair |
| bootstrapping | [05](05-td-prediction.md) | yes, with a table, Markov states and correct step sizes |
| max | this one | it shrinks as the estimates get better |
| several situations in one state | [05](05-td-prediction.md), [08](../2-mountaincar-paper/08-discretization-tile-coding.md) | **no**: change the state |

## 3. When is convergence guaranteed?

Tabular Q-learning converges to $Q^*$ with probability 1 if all three conditions hold:

| # | Condition | In plain words | Often broken by |
|---|---|---|---|
| 1 | every pair $(s,a)$ is updated for ever | never stop exploring | ε that falls to 0 |
| 2 | $\sum \alpha = \infty$ and $\sum \alpha^2 < \infty$ | steps big enough to arrive, small enough to settle | a constant α |
| 3 | finite MDP, bounded rewards | the states are really Markov | coarse discretization |

| Step size ($n$ = visits to that pair) | $\sum\alpha = \infty$ | $\sum\alpha^2 < \infty$ | Valid? |
|---|---|---|---|
| constant 0.1 | yes | no | no: Q keeps moving |
| $1/n$ | yes | yes | yes |
| $1/n^{0.8}$ | yes | yes | yes |
| $1/\sqrt{n}$ | yes | no | no |

$1/n$ is valid but can be very slow. Even-Dar & Mansour (2003) prove that its convergence time can grow exponentially with $1/(1-\gamma)$. With $1/n^\omega$ and $\omega$ between ½ and 1, the growth is only polynomial.

**In practice** people use a constant $\alpha$, or a schedule that ends on a constant floor, like the MountainCar paper ([09k](../2-mountaincar-paper/09k-schedule.md), section 5, checks each schedule against condition 2). You lose the guarantee, not the usefulness. Show convergence with curves and several seeds ([07](07-evaluation.md)).

## 4. Results on slippery FrozenLake

20,000 episodes, 5 seeds, 1,000 greedy test episodes each, settings of [06](06-sarsa-q-learning.md), section 8:

| Method | Success (mean ± std) |
|---|---|
| Q-learning | 73.4% ± 0.4 |
| SARSA | 73.4% ± 0.5 |
| Expected SARSA | 73.2% ± 0.5 |

No measurable difference here. The methods differ when exploration is large **and** mistakes are expensive, as on the cliff.

**MountainCar.** With $\varepsilon = 0.01$ and 3 actions, the next action is greedy 99.3% of the time. SARSA and Q-learning then make almost the same updates.

## 5. Choose

```mermaid
flowchart TD
    A{"Is a mistake during<br/>training dangerous?"} -- yes --> S["SARSA or Expected SARSA"]
    A -- no --> B{"Do you want the best<br/>final policy?"}
    B -- yes --> Q["Q-learning"]
    Q --> C{"Very noisy rewards?"}
    C -- yes --> D["Double Q-learning"]
    C -- no --> K["keep Q-learning"]
```

**Robotics.** On real hardware, exploration breaks things. On-policy methods account for that risk while learning. In simulation a fall is free, so off-policy methods and their better data reuse win.

## 6. Exercises

1. With $\varepsilon = 0$, are SARSA and Q-learning the same?
2. On the cliff, multiply $\varepsilon$ by 0.99 per episode, with no floor. What happens to the gap?
3. Which conditions of section 3 does the MountainCar project break?

<details><summary>Answers</summary>

1. Nearly. Both targets use the greedy value. Small caveat: SARSA picks $a'$ before the update and Q-learning after it, so the behaviour can differ when $s' = s$.
2. Predict first: the gap should close, because SARSA's policy becomes greedy. Then measure it.
3. Potentially all three: some cells are never reached, $\alpha$ is constant, and cells mix states.
</details>

## Recap

- Q-learning: best final path. SARSA: safer while it explores.
- The max overestimates; two estimators reduce it.
- Guarantee = visit everything + shrinking $\alpha$ + Markov states.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), sections 6.4 to 6.7 and Example 6.6 · [Even-Dar & Mansour, 2003](https://jmlr.org/papers/v5/evendar03a.html) · results measured on gymnasium 1.4.0

**Next:** [07 — Evaluation](07-evaluation.md)
