# 09d — Reward shaping (improvement A)

> **Question:** how do you help the agent without changing the task by accident?
> **You need:** [0b](../0-prerequisites/0b-physics-mechanics.md), section 5 (energy) · [06](../1-foundations/06-sarsa-q-learning.md).
> **Project rule:** this page gives the theory and the tests. You write the code.

## 1. Concepts

### 1.1 Why MountainCar needs help

**Intuition.** You search for a treasure, and somebody says "cold" at every step until you touch it. You learn nothing about direction. Shaping makes the voice say "warmer" or "colder".

Every step gives −1 until the flag. Before the first success, the reward shows no direction.

### 1.2 The danger

**Rule 1.** A free bonus can change the task. With "+10 × height at each step", the agent can stay high on the left hill and collect the bonus for ever. This is **reward hacking**.

### 1.3 The safe form

Give each state a score Φ(s), called a **potential**. Pay only the **change** of score.

```
r' = r + γ·Φ(s') − Φ(s)
```

- **r**: original reward. **Φ(s)**: score of the state you leave. **Φ(s')**: score of the state you reach.

```mermaid
flowchart LR
    A["state s<br/>score −9.5"] -->|"score goes up:<br/>small bonus"| B["state s'<br/>score −9.4"]
    B -->|"score goes down:<br/>the bonus is taken back"| A
```

**Why it is safe.** Think of altitude in a hike. Whatever the path, the total climb minus the total descent equals end altitude minus start altitude. With γ = 1:

```
(Φ1 − Φ0) + (Φ2 − Φ1) + (Φ3 − Φ2) = Φ3 − Φ0
```

All the middle terms cancel. No loop can earn points.

**Rule 2 (Ng, Harada & Russell, 1999).** With this form, the best policy stays the same for any Φ. Only the learning speed can change.

**Rule 3.** At the flag (`terminated`), use Φ(s') = 0. At a time-out (`truncated`), use the normal Φ(s').

### 1.4 Choose Φ from the physics

The car must gain mechanical energy to escape ([0b](../0-prerequisites/0b-physics-mechanics.md), section 5):

```
E(x, v) = ½·v² + (0.0025/3)·sin(3x)
           speed      height
```

**Where does the second term come from?** Gravity changes the speed by −0.0025·cos(3x). The potential energy U is the function whose slope is +0.0025·cos(3x). That function is (0.0025/3)·sin(3x).

| Limit | Value | Where |
|---|---|---|
| E_min | −0.000833 | bottom of the valley, stopped |
| E_max | 0.003283 | hilltop at maximum speed (never reached in practice) |

These numbers are tiny next to the reward −1, so scale them:

```
Φ(s) = c · (E(s) − E_max) / (E_max − E_min)          always between −c and 0
```

- **c**: strength of the help. It is a new knob: test 3 values.

![Energy potential over position and velocity, with an energy-pumping run](../assets/09d-energy-potential.png)

**Read it:** darker means more energy. The orange run spirals outward toward dark zones until it escapes.

**Why Φ ≤ 0?** Wiewiora (2003) shows that shaping acts like a different starting table, Q₀ + Φ(s). Low-energy states then start pessimistic and high-energy states stay optimistic. The agent explores toward energy.

### 1.5 What can still go wrong

| Risk | Effect | Defence |
|---|---|---|
| c too small | the help is lost next to −1 | test several c |
| c too large | Q starts far from the truth; a small α needs a long time to repair it | test several c |
| score measured on r' | not comparable with anything | always log the original r |
| value test in [−100, 0] | no longer valid: the shaped optimum is Q − Φ, so up to +c | change the bound to [−100, c] |

## 2. Worked example

State (−0.5, 0.02): the car moves right. γ = 0.99, c = 10, and Φ(s) = −9.509.

| Action | Shaping term | r' = −1 + term |
|---|---|---|
| left: brakes | +0.051 | −0.949 |
| nothing | +0.099 | −0.901 |
| right: pushes with the motion | **+0.148** | **−0.852** |

**Read it:** the action that adds energy gets the best reward. The original reward is −1 for all three.

**Why are all three positive?** Part of each term is (γ − 1)·Φ(s') ≈ +0.094. It comes from γ < 1 and Φ < 0. It is part of the safe form: do not "repair" it.

## 3. Build it yourself

| # | Build | Test |
|---|---|---|
| 1 | E(x, v) | E_min and E_max match section 1.4 |
| 2 | Φ(s) with c | always in [−c, 0] on 10,000 random states |
| 3 | the shaping term | the three numbers of section 2 |
| 4 | the flag rule | `terminated` gives exactly −Φ(s) |
| 5 | telescoping | γ = 1, one recorded episode without flag: the sum equals Φ(end) − Φ(start) |
| 6 | learning uses r', the log keeps r | the logged return equals −steps |

## 4. The hypothesis

> **H-A.** With 50,000 episodes and 10 seeds, at least one c reaches a greedy mean of −110 in fewer episodes than the unshaped agent. The final score on the original reward is not worse.

Test and rejection rule: [09c](09c-architecture-roadmap-evaluation.md), sections 6 and 8.

## 5. Check yourself

1. Why can "+1 each time the speed increases" be exploited?
2. You add the constant 5 to Φ with γ = 1. What changes?
3. Why compare shaped and unshaped agents on the original reward?
4. The paper "rewards energy" without a formula. Write your two sentences.

<details><summary>Answers</summary>

1. The agent can accelerate, brake and accelerate again for ever. The gain is never taken back.
2. Nothing: (Φ_end + 5) − (Φ_start + 5) is the same difference.
3. It is the only common scale, and it is the real task.
4. Example: "The paper mentions an energy reward without defining it (§III). We define it as potential-based shaping on the mechanical energy, which preserves the optimal policy."
</details>

## Cheat sheet

- Pay the change of score, never the score.
- Φ = 0 at the flag only.
- Learn on r', report on r.

**Sources:** [Ng, Harada & Russell, 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) · [Wiewiora, 2003](https://www.jair.org/index.php/jair/article/view/10338) (abstract) · numbers computed from the gymnasium 1.4.0 dynamics

**Next:** [09e — Related implementations](09e-related-implementations.md) · [project hub](README.md)
