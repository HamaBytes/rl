# 06 — SARSA and Q-learning: learn to act

> **Question:** how does an agent improve its own behaviour, one step at a time?
> **You need:** [01](01-bandits.md) (ε-greedy, optimistic start), [03](03-values-bellman.md) (Q, argmax), [05](05-td-prediction.md) (target, TD error). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 7 and 8.
> **New words in this chapter:** control, Q-table, SARSA, Q-learning, Expected SARSA, on-policy, off-policy.

## 1. From measuring to improving

In [05](05-td-prediction.md) the policy was fixed. This was *prediction*. *Control* means finding a better policy.

**Why store $Q$ and not $V$?** To choose an action from $V$ you need the model $P$. From $Q$ you only need the largest value of the row ([03](03-values-bellman.md), section 5).

The agent repeats two things: estimate $Q$ better, then act better on $Q$.

## 2. The Q-table

One row per state, one column per action. The greedy action is the largest value of the row.

| State | left | nothing | right | Greedy action |
|---|---|---|---|---|
| $s_0$ | −12.3 | −14.1 | **−9.8** | right |
| $s_1$ | **−7.0** | −8.2 | −10.5 | left |

## 3. One loop for all the methods

```mermaid
flowchart LR
    S["state s"] --> A["choose a<br/>ε-greedy (01)"]
    A --> E["environment<br/>gives r, s'"]
    E --> T["build the target<br/>section 4"]
    T --> D["δ = target − Q(s,a)"]
    D --> U["Q(s,a) ← Q(s,a) + α·δ"]
    U --> N["s ← s'"]
    N --> S
```

## 4. Three targets

Only the future term changes:

| Algorithm | Target | The next action in the target is |
|---|---|---|
| SARSA | $r + \gamma\, Q(s',a')$ | the one **really taken** |
| Q-learning | $r + \gamma \max_{a'} Q(s',a')$ | the **best** one |
| Expected SARSA | $r + \gamma \sum_{a'} \pi(a' \mid s')\, Q(s',a')$ | the **average** over the policy |

**Where they come from.** SARSA and Expected SARSA sample the Bellman *expectation* equation ([03](03-values-bellman.md), equations 2 and 3). Q-learning samples the Bellman *optimality* equation (equation 4).

**Definitions.**

- **On-policy:** the agent evaluates the policy that collects the data. SARSA is on-policy. Its name is its data: S, A, R, S', A'.
- **Off-policy:** the agent evaluates another policy. Q-learning acts ε-greedily but evaluates the greedy policy.

**Example.** $Q(s,a) = 0.4$, $r = -1$, $Q(s',\cdot) = [0.2,\ 0.9,\ 0.5]$. The next action taken is $a' = 0$. $\alpha = 0.5$, $\gamma = 1$, $\varepsilon = 0.3$.

| | Future term | Target | New $Q(s,a)$ |
|---|---|---|---|
| SARSA | 0.2 | −0.8 | $0.4 + 0.5 \times (-1.2) =$ **−0.2** |
| Q-learning | 0.9 | −0.1 | $0.4 + 0.5 \times (-0.5) =$ **0.15** |
| Expected SARSA | $0.1 \times 0.2 + 0.8 \times 0.9 + 0.1 \times 0.5 = 0.79$ | −0.21 | $0.4 + 0.5 \times (-0.61) =$ **0.095** |

The probabilities are $\varepsilon/3 = 0.1$ for each action, plus 0.7 for the greedy one.

## 5. The Q-learning update in full

$$\text{target} = \begin{cases} r & \text{if terminated} \\ r + \gamma \max_{a'} Q(s',a') & \text{otherwise, truncated included} \end{cases} \tag{1}$$

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\text{target} - Q(s,a)\big] \tag{2}$$

The reason for the two cases is in [05](05-td-prediction.md), section 4.

**Example.** $Q(s,a) = -20$, $r = -1$, $\alpha = 0.1$, $\gamma = 0.99$. If $\max Q(s',\cdot) = -15$, the new value is **−19.585**. If it is −25, the new value is **−20.575**. The calculation is the one of [05](05-td-prediction.md), section 3.

![The old guess moves a fraction alpha toward the target, in both cases](../assets/04-td-error.png)

## 6. Starting values and range of Q

**Optimistic or not?** (idea of [01](01-bandits.md), section 5)

| Task | True values | A table of zeros is |
|---|---|---|
| MountainCar (−1 per step) | negative | optimistic: strong exploration, even with $\varepsilon = 0.01$ |
| FrozenLake (+1 at the goal) | zero or positive | not optimistic: you need a large $\varepsilon$ at first |

**A free bug detector.** Compute the possible range of $Q$. A value outside it is a bug.

For MountainCar with $\gamma = 0.99$, an agent that never arrives gets −1 for ever: $-1/(1 - 0.99) = -100$. So every value stays in **[−100, 0]** when you start from zeros.

## 7. The three knobs

| Knob | Controls | Too small | Too large |
|---|---|---|---|
| $\alpha$ | speed of change | very slow learning | never settles |
| $\gamma$ | planning horizon | ignores a distant goal | slower learning; $\gamma = 1$ needs episodes that end |
| $\varepsilon$ | exploration | stuck on an early habit | keeps acting at random |

![Learning curves for three learning rates on slippery FrozenLake](../assets/04-learning-rate.png)

$\alpha = 0.1$ wins here. $\alpha = 0.8$ learns, then stays low: each random slip rewrites the table. $\alpha = 0.01$ is still climbing after 20,000 episodes.

**Rule.** The best $\alpha$ depends on the training budget. Always state both together.

**Knobs that move.** Many agents shrink $\alpha$ and $\varepsilon$ during training with a *schedule*: big at the start, small at the end. The MountainCar paper does it with its "decay" knob. Formula, worked numbers and traps: [09k](../2-mountaincar-paper/09k-schedule.md).

## 8. Build it yourself

| # | Step | Question to answer before you write it |
|---|---|---|
| 1 | create the table | which shape? which start value, and is it optimistic? |
| 2 | start an episode | when do you pass a seed, and when not? |
| 3 | choose an action | what happens when several values are equal? |
| 4 | step the environment | which of the five values do you need? |
| 5 | compute the target | which flag removes the future? |
| 6 | compute $\delta$, then move $Q(s,a)$ by $\alpha\delta$ | do you read $Q(s,a)$ before you change it? |
| 7 | $s \leftarrow s'$, then test the end | which flags stop the loop? |
| 8 | after the episode: reduce $\varepsilon$, save the return | is $\varepsilon$ saved too, so that you can check the schedule? |

**Test the update alone first** with the numbers of section 5, then with exercise 1. Only then train.

**Reference results.** $\alpha = 0.1$, $\gamma = 0.99$, $\varepsilon$ from 1, × 0.9995 per episode, down to 0.05. Slippery FrozenLake, 20,000 episodes, 5 seeds, 1,000 greedy test episodes each:

| Policy | Success |
|---|---|
| random | 1.5% |
| Q-learning | **73.4% ± 0.4** |
| dynamic programming, with the model ([03b](03b-dynamic-programming.md)) | 74.0% |

## 9. Traps

| Symptom | Likely cause | Check |
|---|---|---|
| score flat from start to end | ε falls too fast, or too few episodes | count how often the goal is reached |
| curve rises, then swings | α too large | divide α by 5 |
| good in training, bad in test | the test uses another environment setting | compare both `gym.make` calls |
| values below the possible range | wrong sign, or target not cut at the end | section 6 |
| the agent repeats one action | no random tie-break | [01](01-bandits.md), section 4 |

## 10. Link to your projects

- **Embedded.** The trained policy is a table lookup: no matrix product, constant time. It runs on any microcontroller ([17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md)).
- **Robotics.** Learning directly on hardware is slow: 20,000 episodes of 10 s are 55 hours. Train in simulation first ([14](../3-beyond-tables/14-sim-to-real.md)).

## 11. Exercises

1. $\alpha = 0.5$, $Q(s,a) = -10$, $r = -1$, and the car reaches the flag. New $Q(s,a)$?
2. $Q(s,a) = 0.5$, $r = 0$, $\max Q(s',\cdot) = 0.8$, $\alpha = 0.1$, $\gamma = 0.9$. New $Q(s,a)$?
3. $Q(s,a) = 0$, $r = -1$, $Q(s',\cdot) = [-2, -1, -3]$, $a' = 2$, $\alpha = 0.1$, $\gamma = 0.9$, $\varepsilon = 0.3$. Compute the three updates of section 4.
4. What do $\alpha = 0$ and $\alpha = 1$ do?
5. What happens on MountainCar if the table starts at −100 instead of 0?
6. You cut the future on `terminated or truncated` instead of `terminated`. Which states get wrong values?

<details><summary>Answers</summary>

1. Target = −1. New $Q = -10 + 0.5 \times 9 = -5.5$.
2. Target = 0.72, $\delta = 0.22$, new $Q = 0.522$.
3. SARSA: target −3.7, new $Q = -0.37$. Q-learning: −1.9, −0.19. Expected SARSA: $0.1 \times (-2) + 0.8 \times (-1) + 0.1 \times (-3) = -1.3$, target −2.17, new $Q = -0.217$.
4. $\alpha = 0$ never learns. $\alpha = 1$ replaces the old guess by the target; fine only without randomness.
5. Tried actions rise above −100 and look better than untried ones. The agent repeats what it tried first and explores only through $\varepsilon$.
6. The states where the time limit happens to fall. They are taught "no future", which is false.
</details>

## Recap

- $Q(s,a) \leftarrow Q(s,a) + \alpha\,[\text{target} - Q(s,a)]$.
- SARSA: $Q(s',a')$. Q-learning: $\max Q(s',\cdot)$. Expected SARSA: average.
- On-policy = evaluates what it does. Off-policy = evaluates something else.
- Zeros are optimistic when the rewards are negative.
- Report $\alpha$ with its budget.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), sections 6.4 to 6.6 · results measured on gymnasium 1.4.0

**Next:** [06b — Convergence, and which method to choose](06b-convergence-and-choice.md) · project track: [07 — Evaluation](07-evaluation.md), then [08 — Discretization](../2-mountaincar-paper/08-discretization-tile-coding.md)
