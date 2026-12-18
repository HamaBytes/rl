# 04 — Q-learning

> **Question:** how does an agent learn the best actions from experience, one step at a time?
> **You need:** [01](01-mdp-bellman.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 7 and 8.

## 1. What it is

**Definition.** Q-learning estimates Q\*(s,a), the value of each action when you play well afterwards, from samples (s, a, r, s').

```mermaid
flowchart LR
    S["state s"] --> A["choose a<br/>ε-greedy"]
    A --> E["environment<br/>gives r, s'"]
    E --> T["target<br/>r + γ·max Q(s',·)"]
    T --> D["TD error δ<br/>target − Q(s,a)"]
    D --> U["Q(s,a) ← Q(s,a) + α·δ"]
    U --> N["s ← s'"]
    N --> S
```

## 2. The Q-table

**Rule 1.** One row per state, one column per action. The best action is the largest value in the row.

| State | left | nothing | right | Greedy action |
|---|---|---|---|---|
| s₀ | −12.3 | −14.1 | **−9.8** | right |
| s₁ | **−7.0** | −8.2 | −10.5 | left |

## 3. ε-greedy: explore or exploit

**Rule 2.** With probability ε take a random action. Otherwise take the best one.

```mermaid
flowchart TD
    R["draw u between 0 and 1"] --> Q{"u < ε ?"}
    Q -- yes --> X["explore: random action"]
    Q -- no --> B["find the largest Q(s,·)"]
    B --> K{"several equal?"}
    K -- yes --> C["pick one of them at random"]
    K -- no --> G["take it"]
```

**Example.** ε = 0.1 and 3 actions. The greedy action is chosen with probability 0.9 + 0.1/3 = **0.933**, because a random pick can also land on it.

**Trap.** `np.argmax` on a row of zeros always returns action 0. Break ties at random.

## 4. The update rule

```
target  = r + γ·max_a' Q(s',a')        if the episode goes on, or was truncated
target  = r                            if terminated
δ       = target − Q(s,a)
Q(s,a)  ← Q(s,a) + α·δ
```

- **α** (learning rate): how far you move toward the target, from 0 to 1.
- **γ**: discount factor. **max_a'**: the best action in the next state.

**Rule 3.** Cut the future only when `terminated`. When `truncated`, keep it: the time limit is not part of the task (Pardo et al., 2018).

| End of the step | Target | Why |
|---|---|---|
| normal step | r + γ max Q(s',·) | the episode continues |
| `terminated` | r | nothing comes after |
| `truncated` | r + γ max Q(s',·) | the state still had a future |

**Exception.** If the time limit *is* the task ("best score in 60 s"), treat it as a real end and add the remaining time to the state. This is the other case in the same paper.

## 5. The TD error

**Definition.** TD = *temporal difference*: the gap between two guesses of the same quantity, made one step apart. δ measures **surprise**.

- **Old guess:** Q(s,a), before the step.
- **New guess:** r + γ max Q(s',·), after the step. It is better because r is now a fact.

| δ | Meaning | Q(s,a) |
|---|---|---|
| δ > 0 | better than expected | goes up |
| δ < 0 | worse than expected | goes down |
| δ = 0 | as expected | does not move |

**Example.** Q(s,a) = −20, r = −1, α = 0.1, γ = 0.99.

| | Good landing | Bad landing |
|---|---|---|
| max Q(s',·) | −15 | −25 |
| target | −1 + 0.99 × (−15) = −15.85 | −1 + 0.99 × (−25) = −25.75 |
| δ | −15.85 + 20 = **+4.15** | −25.75 + 20 = **−5.75** |
| new Q(s,a) | −20 + 0.1 × 4.15 = **−19.585** | −20 − 0.1 × 5.75 = **−20.575** |

![The old guess moves a fraction alpha toward the target, in both cases](../assets/04-td-error.png)

**Two traps**

1. δ is not the reward. Above, r = −1 in both columns, but δ changes sign.
2. A small δ does not prove Q is right. The target uses Q(s',·), another guess (*bootstrapping*, explained in [05b](05b-markov-bootstrapping-bias.md), section 3). At Q = Q\*, δ is zero **on average**; a random environment still gives nonzero δ on single steps.

## 6. The three knobs

| Knob | Controls | Too small | Too large |
|---|---|---|---|
| α | speed of change | very slow learning | never settles |
| γ | planning horizon | ignores a distant goal | slower learning; needs episodes that end if γ = 1 |
| ε | exploration | stuck on an early habit | keeps acting at random |

![Learning curves for three learning rates on slippery FrozenLake](../assets/04-learning-rate.png)

**Read it:** α = 0.1 wins. α = 0.8 learns, then stays low: each random slip rewrites the table. α = 0.01 is still climbing after 20,000 episodes.

**Rule 4.** The best α depends on the training budget. Always state both together.

## 7. Initialization is exploration

**Rule 5.** If every true value is negative, a table of zeros is **optimistic**. An untried action looks better than a tried one, so the agent tries it.

| Task | True values | Table of zeros is |
|---|---|---|
| MountainCar (−1 per step) | negative | optimistic: strong exploration, even with ε = 0.01 |
| FrozenLake (+1 at the goal) | zero or positive | not optimistic: you need a large ε at first |

## 8. A free bug detector

**Rule 6.** Compute the possible range of Q. A value outside it is a bug.

For MountainCar with γ = 0.99: −1/(1 − 0.99) = −100, so every Q-value stays in **[−100, 0]** when you start from zeros.

Reading a value: Q = −63.4 means about 100 steps to the flag ([01](01-mdp-bellman.md), section 3).

## 9. Build it yourself

| # | Step | Question to answer before you write it |
|---|---|---|
| 1 | create the table | which shape? which start value, and is it optimistic? |
| 2 | start an episode | when do you pass a seed, and when not? |
| 3 | choose an action | what happens when several values are equal? |
| 4 | step the environment | which of the five values do you need? |
| 5 | compute the target | which flag removes the future? |
| 6 | compute δ, then move Q(s,a) by α·δ | do you read Q(s,a) before you change it? |
| 7 | s ← s', then test the end | which flags stop the loop? |
| 8 | after the episode: reduce ε, save the return | is ε saved too, so that you can check the schedule? |

**Test the update alone first.** Feed it the two columns of section 5. You must get −19.585 and −20.575. Then test a terminated step: exercise 1 gives −5.5. Only then train.

**Reference results.** α = 0.1, γ = 0.99, ε from 1 × 0.9995 per episode down to 0.05. On slippery FrozenLake, 20,000 episodes, 5 seeds, 1,000 greedy test episodes each:

| Policy | Success |
|---|---|
| random | 1.5% |
| Q-learning | **73.4% ± 0.4** |
| dynamic programming, with the model | 74.0% |

Q-learning gets within 1 point of the DP policy without ever seeing P.

## 10. Traps

| Symptom | Likely cause | Check |
|---|---|---|
| score flat from start to end | ε falls too fast, or too few episodes | count how often the goal is reached |
| curve rises, then swings | α too large | divide α by 5 |
| good in training, bad in test | test uses another environment setting | compare both `gym.make` calls |
| values below the possible range | wrong sign, or target not cut at the end | rule 6 |
| agent repeats one action | no random tie-break | section 3 |

## 11. Robotics link

- The trained policy is a table lookup: no matrix product, a few bytes per state, constant time. It runs on any microcontroller.
- Learning directly on hardware is slow: 20,000 episodes of 10 s are 55 hours. Train in simulation first ([14](../3-beyond-tables/14-sim-to-real.md)).

## 12. Exercises

1. α = 0.5, Q(s,a) = −10, r = −1, and the car reaches the flag. New Q(s,a)?
2. Q(s,a) = 0.5, r = 0, max Q(s',·) = 0.8, α = 0.1, γ = 0.9. New Q(s,a)?
3. What do α = 0 and α = 1 do?
4. What happens on MountainCar if the table starts at −100 instead of 0?
5. You cut the future on `terminated or truncated` instead of `terminated`. Which states get wrong values?

<details><summary>Answers</summary>

1. Target = −1. New Q = −10 + 0.5 × 9 = −5.5.
2. Target = 0.72, δ = 0.22, new Q = 0.522.
3. α = 0 never learns. α = 1 replaces the old guess by the target; fine only without randomness.
4. Tried actions rise above −100 and look better than untried ones. The agent repeats what it tried first and explores only through ε.
5. The states where the time limit happens to fall. They are taught "no future", which is false.
</details>

## Cheat sheet

- Q(s,a) ← Q(s,a) + α·[r + γ max Q(s',·) − Q(s,a)].
- `terminated` cuts the future, `truncated` does not.
- δ = surprise = target − old guess.
- Zeros are optimistic when rewards are negative.
- Report α with its budget.

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), section 6.5 · [Pardo et al., 2018, *Time Limits in RL*](https://proceedings.mlr.press/v80/pardo18a.html) · results measured on gymnasium 1.4.0

**Next:** [05 — The TD family](05-td-control.md) · project track: [08 — Discretization](../2-mountaincar-paper/08-discretization-tile-coding.md)
