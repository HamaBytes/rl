# 16 — Control and RL: when to use which

> **Question:** a motor must go to a position. Do you need RL, or is a classic controller enough?
> **You need:** [0b](../0-prerequisites/0b-physics-mechanics.md), [06](../1-foundations/06-sarsa-q-learning.md).

## 1. The classic answer: PD and PID

**Intuition.** You park a car. Far from the wall you drive faster (P). You brake because you are moving fast (D). If you always stop 5 cm short, you add a little more (I).

```
command = Kp × error  −  Kd × velocity  +  Ki × (sum of past errors × dt)
```

| Term | Mechanical twin | Too large |
|---|---|---|
| **P**: proportional to the error | a spring that pulls to the target | oscillation |
| **D**: against the velocity | a damper, like a shock absorber | amplifies sensor noise |
| **I**: accumulates the error | a patient hand that keeps pushing | slow swings; keep it limited (*anti-windup*) |

**Example.** Target 0, position 0.3, velocity 0.2, Kp = 4, Kd = 2: −4 × 0.3 − 2 × 0.2 = **−1.6**. The motor accepts −1 to 1, so it receives **−1** (saturation).

## 2. Control and RL speak the same language

| Control | RL |
|---|---|
| controller | policy |
| plant | environment |
| command u | action a |
| cost (minimize) | reward = −cost (maximize) |
| sampling period | one step |
| model known | dynamic programming ([03b](../1-foundations/03b-dynamic-programming.md)) |

**The bridge: LQR.** Take a linear system and a quadratic cost. The Bellman equation then has an exact solution, and the best policy is simply command = −K × state. No learning is needed.

**Example, one variable.** System x' = x + u. Cost x² + u² per step. Suppose the total future cost is P·x².

1. Bellman: P·x² = x² + min over u of [ u² + P·(x + u)² ]
2. The best u is −K·x with K = P/(1 + P)
3. Put it back: P = 1 + P/(1 + P), which gives P² = P + 1
4. P ≈ **1.618** and K ≈ **0.618**

Check: 1.618/2.618 = 0.618. Meaning: remove about 62% of the error at each step. You just solved a Bellman equation for a machine.

## 3. Which one should you choose?

```mermaid
flowchart TD
    A{"Can a PID do it<br/>well enough?"} -- yes --> P["PID. Stop here."]
    A -- no --> B{"Do you have<br/>a good model?"}
    B -- "yes, nearly linear" --> L["LQR"]
    B -- "yes, with limits<br/>and constraints" --> M["MPC: plan at each step"]
    B -- "no, or contacts<br/>are too complex" --> C{"Do you have<br/>a simulator?"}
    C -- yes --> R["RL in simulation,<br/>then transfer"]
    C -- no --> D["PID + small learned correction<br/>(residual RL)"]
```

**Rule 1.** Always build the classic controller first. It is your baseline, your safety backup, and sometimes your final answer.

**Residual RL** (Johannink et al., 2018): command = classic controller + RL correction. The controller does the known part. RL learns only what is missing, such as friction and contacts.

## 4. Time: the period and γ

**Rule 2 (rule of thumb).** Decide 10 to 30 times faster than the motion you want to control. If the axis needs 0.5 s to react, use a period of about 17 to 50 ms.

**Too fast is also bad for learning.** With a tiny period, one action changes almost nothing. All Q-values of a state become nearly equal, and noise hides the difference.

**Rule 3.** γ belongs to a period. The horizon in **seconds** is dt/(1 − γ). If you change dt, change γ:

```
new γ = old γ ^ (new dt / old dt)
```

**Example.** dt = 50 ms and γ = 0.97: horizon 0.05/0.03 = **1.67 s**. For dt = 10 ms: 0.97^0.2 = **0.9939**, horizon 0.01/0.0061 = **1.64 s**. About the same. With γ = 0.97 kept by mistake, the horizon would fall to 0.33 s.

## 5. Delay breaks the Markov property

**Intuition.** You shower in an old hotel. The water reacts 5 seconds late. You turn, nothing happens, you turn more, and you burn yourself. The missing information is: "which turns are still in the pipe?"

```mermaid
sequenceDiagram
    participant P as Policy
    participant Q as Waiting commands
    participant M as Motor
    P->>Q: command chosen at step t
    Note over Q: 2 steps of delay
    Q->>M: command acts at step t+2
    M->>P: position, velocity
```

Position and velocity no longer describe the situation. Two identical measurements can have different futures.

| Repair | How | Price |
|---|---|---|
| ignore it | keep (x, v) | works only for small delays |
| add the waiting commands to the state | (x, v, last d commands) | table × 3^d: with d = 4, 81 times larger |
| **predict** | use a model to compute where the axis will be when the command lands | needs a model; the table keeps its size |

**Example of prediction.** x = 0.50, v = −0.40, dt = 0.05 s, 2 steps of delay, no power waiting, friction ignored: x becomes 0.50 − 0.02 − 0.02 = **0.46**. Decide for 0.46, not for 0.50.

## 6. Real result: a motor axis

Simulated axis: full power gives 2 units/s², friction 0.5 per s, period 50 ms, episodes of 4 s. Q-learning has 3 actions (−1, 0, +1) and a 15 × 15 grid. Score = cost, **lower is better**; power off costs 17.4. Q-learning: 16,000 episodes, 5 seeds, mean ± std.

![Cost of each controller against the delay](../assets/16-delay.png)

| Controller | No delay | 100 ms | 200 ms |
|---|---|---|---|
| PD, tuned without delay | **2.29** | 3.06 | 6.10 |
| PD, tuned for this delay | **2.29** | **2.67** | **3.28** |
| Q-learning, state (x, v) | 2.46 ± 0.06 | 3.71 ± 0.50 | 9.34 ± 4.82 |
| Q-learning, waiting commands added | – | 5.65 ± 1.41 | 22.39 ± 2.04 |
| Q-learning, predicted state | – | 2.98 ± 0.15 | 3.70 ± 0.22 |

**Read it:**

1. The PD controller wins everywhere on this simple axis. That is rule 1, measured.
2. Delay hurts every controller. A PD tuned without delay costs 2.7 times more at 200 ms.
3. Adding the waiting commands is correct in theory. With 81 times more cells and the same budget, it scored worse than power off.
4. Prediction gives RL most of its quality back. Here the model is perfect; on hardware it will not be.

**Rule 4.** Before you add variables to a state, ask whether physics can compute them.

## 7. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | the axis: v then x ([0b](../0-prerequisites/0b-physics-mechanics.md), section 1) | power off, v = 1: v halves in about 1.4 s |
| 2 | a PD with saturation | the example of section 1 gives −1 |
| 3 | try 5 values of Kp and 5 of Kd | the cost falls far below power off |
| 4 | Q-learning on a 15 × 15 grid, reward = −cost | close to the PD, not better by much |
| 5 | a queue of waiting commands | with delay 0 the results are identical to step 4 |
| 6 | the predictor | delay 2: it beats the plain state on most seeds |

Cost per step used above: x² + 0.05·v² + 0.01·u². Your numbers will differ with another grid or start distribution. The **order** of the methods is what you should recover.

## 8. Check yourself

1. Kp = 2, Kd = 1, position 0.1, velocity 0.3, target 0. Command?
2. γ = 0.99 at 100 Hz. Horizon in seconds?
3. Delay of 3 steps and 3 actions. How many times larger is the table with waiting commands?
4. Your D term makes the motor noisy. Why?

<details><summary>Answers</summary>

1. −0.2 − 0.3 = −0.5.
2. 0.01/0.01 = 1 s.
3. 3³ = 27.
4. Velocity is computed from differences of a noisy position, divided by a small dt. Filter it, or lower Kd.
</details>

**Sources:** [Johannink et al., 2018, residual RL](https://arxiv.org/abs/1812.03201) · results: own simulation, 5 seeds

**Next:** [17 — A policy on a microcontroller](17-policy-on-microcontroller.md)
