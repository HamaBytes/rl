# 09b — Theory applied to the project

> **Use:** every formula of the project, with MountainCar numbers. One section = one rule to defend.
> **Details:** each section links to the chapter that explains it. **Formulas hard to read?** [0a](../0-prerequisites/0a-maths-for-rl.md) explains the symbols, [0b](../0-prerequisites/0b-physics-mechanics.md) the physics.

```mermaid
flowchart LR
    M["1 MDP"] --> V["2 Values"] --> U["3 Update"] --> D["4 Grid"] --> T["5 Tiles"]
    U --> X["6 Exploration"]
    U --> S["7 Shaping"]
    D --> C["8 Convergence"]
    T --> C
    X --> C
    S --> C
    C --> E["9 Evaluation"]
```

## 1. The problem

| Item | Value |
|---|---|
| state | x ∈ [−1.2, 0.6], v ∈ [−0.07, 0.07] |
| actions | 0 left, 1 nothing, 2 right |
| dynamics | v' = clip(v + (a−1)·0.001 − 0.0025·cos(3x)); x' = clip(x + v') |
| left wall | if x' = −1.2 and v' < 0, then v' = 0 |
| start | x uniform in [−0.6, −0.4], v = 0 |
| reward | −1 per step, last step included |
| `terminated` | x' ≥ 0.5 and v' ≥ 0 |
| `truncated` | 200 steps |

**Rule 1.** The engine (0.001) is weaker than gravity (up to 0.0025). The car must first go away from the flag. → [02](../1-foundations/02-states-markov-mdp.md), section 7

**Rule 2.** Every step gives −1, so the reward shows no direction before the first success. This is a *sparse reward* problem in practice.

## 2. What a Q-value means

```
Q = −(1 − γ^T) / (1 − γ)          T = steps to the flag
```

| T | 1 | 50 | 100 | 150 | never |
|---|---|---|---|---|---|
| Q at γ = 0.99 | −1.0 | −39.5 | −63.4 | −77.9 | −100 |

**Rule 3.** With γ = 0.99, all values stay in [−100, 0]; in general in [−1/(1 − γ), 0]. Assert it in your code. With γ = 1 there is no lower bound: H3 tests γ = 1.0, so skip the assert there.

**Why "never" is −100 and not −86.6:** you bootstrap on `truncated`, so the agent learns the value of a task without a time limit.

## 3. The update

```
Q(s,a) ← Q(s,a) + α·[ r + γ·max Q(s',·) − Q(s,a) ]          (future = 0 if terminated)
```

**Example, first update of the baseline.** Q = 0, r = −1, max Q(s',·) = 0, α = 0.008: new Q = 0.008 × (−1) = **−0.008**.

**How slow is that?** If the target stayed fixed, the remaining error after n updates would be (1 − α)ⁿ. To remove half of it:

- α = 0.008: ln 2 / 0.008 ≈ **87** updates of the same cell
- α = 0.05: ≈ **14** updates

**Rule 4.** A small α needs a large budget. So state the budget with every result, and compare α values (H2) at the same budget. → [06](../1-foundations/06-sarsa-q-learning.md)

## 4. The grid

```
i = floor( (x − low)/(high − low)·N ), limited to 0 … N−1
```

With N = 12: cells are 0.15 wide in position and 0.0117 in velocity. 144 cells, 432 values.

**Rule 5.** One push changes the speed by 0.001, which is 12 times less than a cell. The car often stays in the same cell for several steps. The update then bootstraps from its own cell. → [08](08-discretization-tile-coding.md)

## 5. Tile coding

| Item | Formula | 8 tilings of 8 × 8 |
|---|---|---|
| value | sum of n active weights | 8 numbers |
| update | (α/n)·δ per active weight | α/8 |
| memory | n·(m+1)²·3 | 1,944 |

**Rule 6.** With one tiling and no shift you get the grid. The comparison then isolates one change.

## 6. Exploration

**Rule 7.** Zeros are optimistic because every true value is negative. Most early exploration comes from the initial table, not from ε = 0.01.

| Change | Prediction |
|---|---|
| ε from 0.01 to 0.1 | more random actions, so lower training scores |
| start at −100 instead of 0 | much slower learning; a cheap control experiment |

## 7. Shaping

```
r' = r + γ·Φ(s') − Φ(s)          Φ(s') = 0 if terminated
Φ = c·(E − E_max)/(E_max − E_min),   E = ½v² + (0.0025/3)·sin(3x)
```

**Rule 8.** This form never changes the optimal policy. Always evaluate with the original reward. → [09d](09d-reward-shaping.md)

## 8. Convergence

**Rule 9.** No guarantee here: cells are not Markov, some are never reached, and a constant α never settles.

Show three facts instead: the greedy curve is flat, the seeds agree, and the threshold is reached **and kept**.

| Meaning of "decay" | Formula | Valid step sizes? |
|---|---|---|
| none | α constant | no |
| per episode e, log ([09k](09k-schedule.md), most likely) | max(floor, min(1, 1 − log₁₀(e/d))) | no: it ends on a constant floor |
| per episode k | α₀·d/(d + k) | not guaranteed: cells visited late get tiny steps |
| per visit n | 1/(1 + n)^ω | yes for ½ < ω ≤ 1; prefer ω < 1, faster in theory |

## 9. Evaluation

**Rule 10.** Return = −steps. They are one metric.

**Rule 11.** Greedy, no update, 100 fixed start states, 10 training seeds. → [07](../1-foundations/07-evaluation.md)

## 10. Explain it in one minute each

1. Why is a value below −100 a bug?
2. Why cut the future on `terminated` but not on `truncated`?
3. Why does the agent explore with ε = 0.01?
4. Why does γ = 0.55 fail?
5. Is tile coding still a table?
6. Why can shaping not create a better optimum?
7. Why is one seed not enough?

<details><summary>Answers</summary>

1. The worst case is −1 forever: −1/(1 − 0.99) = −100.
2. After the flag nothing follows. After a time-out the car still has a future.
3. Zeros are above every true value, so untried actions look best.
4. Horizon of about 2 steps: all states more than 10 steps away have values within 0.01 of −2.22, so near and far look the same.
5. No. The value is a sum over several tables: linear function approximation.
6. The optimal policy of r' is the optimal policy of r. Only learning speed changes.
7. You cannot separate the method from luck.
</details>

**Sources:** gymnasium 1.4.0 source · [Ng et al., 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) · [Even-Dar & Mansour, 2003](https://jmlr.org/papers/v5/evendar03a.html) · [Pardo et al., 2018](https://proceedings.mlr.press/v80/pardo18a.html)

**Next:** [09c — Architecture, roadmap, evaluation plan](09c-architecture-roadmap-evaluation.md) · [project hub](README.md)
