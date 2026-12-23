# 04 — Monte Carlo methods

> **Question:** without a model, how do you learn values from complete episodes?
> **You need:** [01](01-bandits.md) (running average, ε-greedy, bias), [03](03-values-bellman.md) (V, Q). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 5, 6 and 8.
> **New words in this chapter:** Monte Carlo, first-visit, every-visit.

## 1. The idea

**Definition.** Monte Carlo (MC) = play full episodes, record the return after each state, and average.

Analogy: to learn how long your commute takes, drive it 20 times and average.

```mermaid
flowchart LR
    P["Play one full episode"] --> G["Go backward:<br/>G = r + γG"]
    G --> U["Average G into Q(s,a)"]
    U --> I["Act ε-greedy on Q"]
    I --> P
```

**Rule 1.** MC needs episodes that end. No end, no return, no learning.

## 2. First-visit and every-visit

| Variant | Which returns count | Property |
|---|---|---|
| first-visit | only the first time s appears in an episode | unbiased: each return is an independent sample |
| every-visit | every time s appears | biased for few episodes; the bias vanishes with more data |

Both converge to the true value (Sutton & Barto, section 5.1).

**Example.** Episode s0 →(r=1)→ s1 →(r=0)→ s0 →(r=2)→ end, with γ = 1. Go backward:

1. Time 2, state s0: G = 2
2. Time 1, state s1: G = 0 + 2 = 2
3. Time 0, state s0: G = 1 + 2 = 3

- First-visit V(s0) = **3**.
- Every-visit V(s0) = (3 + 2) / 2 = **2.5**.

## 3. The incremental mean

**Idea.** This is the running average of [01](01-bandits.md), section 2. The target is now the return G instead of one reward.

```
V(s) ← V(s) + (1/N) · [ G − V(s) ]
```

- **N**: how many returns you have seen for s.
- **G − V(s)**: how wrong the old average was.

**Example.** V = 4 after 4 returns. The 5th return is 9: V = 4 + (1/5)(9 − 4) = **5**.

**Rule 2.** Almost every update in this course has this shape: **old + step × (target − old)**. The methods of the next chapters differ only in the target.

**Trap.** Use 1/N when the policy is fixed. When you improve the policy while you learn, old returns come from worse policies and 1/N forgets them slowly. A constant step α forgets faster.

## 4. Exploration is mandatory

**Rule 3.** An action you never try never gets a value. Two ways to guarantee exploration:

| Way | How | Practical? |
|---|---|---|
| exploring starts | start each episode in a random (s,a) | rarely: you cannot teleport a robot |
| ε-greedy ([01](01-bandits.md), section 4) | random action with probability ε | yes, the standard choice |

## 5. Build it yourself: first-visit MC control

| # | Step | Trap |
|---|---|---|
| 1 | play a full episode with ε-greedy, store every (s, a, r) | no learning yet |
| 2 | note the **first** time step of each (s, a) | do it going forward |
| 3 | go backward: G = r + γ·G | going forward costs T² operations |
| 4 | at a first visit: N += 1, then Q += (G − Q)/N | one counter per (s, a), not per state |
| 5 | reduce ε, keep a floor such as 0.05 | ε = 0 stops all learning of new actions |

**Reference results**

Success of the greedy policy over 1,000 test episodes, 5 training seeds (mean ± standard deviation):

| Task | Training | Monte Carlo | Q-learning ([06](06-sarsa-q-learning.md)) |
|---|---|---|---|
| FrozenLake, no slip | 2,000 episodes | 80% ± 45 (four seeds at 100%, one at 0%) | 100% ± 0 |
| FrozenLake, slippery | 20,000 episodes | 26.9% ± 13.3 | 73.4% ± 0.4 |

![Learning curves of Monte Carlo and Q-learning on slippery FrozenLake](../assets/03-mc-vs-td.png)

**Read it:** MC learns less and its seeds disagree much more. Two causes: each return carries the randomness of a whole episode, and the 1/N average keeps returns from old, bad policies.

**The ε schedule matters.** These runs multiply ε by 0.9995 per episode. After 2,000 episodes ε is still 0.37. With × 0.999 or faster, Monte Carlo without slip reaches 100% on the same five seeds (checked on 23 Dec 2026).

This compares these two implementations with these settings. It is not a law: with another step size, MC can do better.

## 6. Strengths and limits

| Strength | Limit |
|---|---|
| no model needed | needs episodes that end |
| does not bootstrap ([03b](03b-dynamic-programming.md), section 3): no error copied from other states | high variance |
| suffers less when states are not Markov | learns only at the end of an episode |

## 7. Why MC fails on MountainCar

1. At first every episode is cut at 200 steps. Every undiscounted return from the start is −200.
2. Identical returns carry no information about which action is better.
3. A cut episode has no true return: the car still had a future.

The next chapter fixes this by learning at every step ([05](05-td-prediction.md)).

## 8. Robotics link

MC suits short trials with a clear end: one throw, one jump, one grasp. Policy-gradient methods such as REINFORCE ([12](../3-beyond-tables/12-policy-gradients.md)) use MC returns.

## 9. Exercises

1. Episode s0 →(0)→ s1 →(0)→ s0 →(1)→ end, γ = 1. First-visit and every-visit V(s0)?
2. In your build, replace the 1/N step by a constant 0.02 and rerun the slippery test. Does it help?
3. An episode lasts 10,000 steps with one reward at the end. Why is MC slow here?

<details><summary>Answers</summary>

1. Both give 1: the two returns are 1 and 1.
2. Measure it with 5 seeds, and report mean and spread before you conclude.
3. One update per 10,000 steps, and that return mixes the luck of 10,000 actions. You cannot tell which one mattered.
</details>

## Cheat sheet

- MC target = the real return G, known only at the end.
- First-visit is unbiased; variance is high.
- No bootstrapping, no model, but episodes must end.

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), chapter 5 · results measured on gymnasium 1.4.0

**Next:** [05 — TD prediction](05-td-prediction.md)
