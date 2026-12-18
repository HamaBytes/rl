# 01 — MDP, return and Bellman equations

> **Question:** how do you write an RL problem precisely, and what does "a good state" mean?
> **You need:** [00](00-gymnasium.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 2 to 5 and 7. **Physics:** [0b](../0-prerequisites/0b-physics-mechanics.md), sections 1 to 5.

## 1. The MDP

**Definition.** A Markov Decision Process (MDP) describes the problem with five elements: (S, A, P, R, γ).

| Symbol | Name | In plain words | MountainCar-v0 |
|---|---|---|---|
| S | states | where you can be | (position x, velocity v) |
| A | actions | what you can do | push left, nothing, push right |
| P(s'\|s,a) | transition | where you land next | the physics (no randomness) |
| R | reward | the score of one step | −1 per step |
| γ | discount factor | how much the future counts, from 0 to 1 | **your choice** |

**Rule 1 (Markov property).** The next state depends only on the current state and action, not on the history.

| Situation | Markov? | Why |
|---|---|---|
| chess position, plus side to move and castling rights | yes | the past adds nothing |
| one photo of a moving ball | no | the speed is missing |
| position **and** velocity of the car | yes | the physics uses nothing else |
| position of the car only | no | the speed is missing |

Full explanation, with two cars in the same cell: [05b](05b-markov-bootstrapping-bias.md), section 2.

## 2. The return

**Idea.** You do not want the best next reward. You want the best total.

```
G_t = r_(t+1) + γ·r_(t+2) + γ²·r_(t+3) + …
G_t = r_(t+1) + γ·G_(t+1)
```

- **G_t**: the return, the total reward counted from time t.
- **r_(t+1)**: the reward received after the action at time t.
- **γ**: each step into the future multiplies the reward by γ once more.

**Rule 2.** Return now = reward now + γ × return from the next step. Every algorithm in this course comes from this line.

**Example.** Rewards 0, 0, 0, 1 and γ = 0.9. Work backward:

1. G_3 = 1
2. G_2 = 0 + 0.9 × 1 = 0.9
3. G_1 = 0 + 0.9 × 0.9 = 0.81
4. G_0 = 0 + 0.9 × 0.81 = **0.729**

Meaning: a reward of 1 that is three steps away is worth 0.729 today.

**Build it yourself.** A function that takes a list of rewards and γ, and goes from the last reward to the first.

| Check | Expected |
|---|---|
| rewards 0, 0, 0, 1 with γ = 0.9 | 0.729 |
| one hundred rewards of −1 with γ = 0.99 | −63.397 |

## 3. The discount factor is a planning horizon

**Rule 3.** The agent plans about 1/(1 − γ) steps ahead: 100 steps for γ = 0.99, 10 for 0.9, about 2 for 0.55.

In MountainCar each step costs −1. If the flag is T steps away:

```
G = −(1 − γ^T) / (1 − γ)
```

| Steps T to the flag | γ = 0.99 | γ = 0.9 | γ = 0.55 |
|---|---|---|---|
| 1 | −1.00 | −1.00 | −1.00 |
| 10 | −9.56 | −6.51 | −2.22 |
| 50 | −39.50 | −9.95 | −2.22 |
| 100 | −63.40 | −10.00 | −2.22 |
| 200 | −86.60 | −10.00 | −2.22 |

![Value of a state against its distance to the flag, for three discount factors](../assets/01-gamma-horizon.png)

**Read it:** where the curve is flat, the agent cannot tell "near" from "far". With γ = 0.55 that happens after about 10 steps, so learning fails.

**Trap.** γ = 1 is fine only if every episode ends. Without an end, the sum can be infinite.

## 4. Policy and values

| Symbol | Name | Question it answers |
|---|---|---|
| π(a\|s) | policy | what do I do in s? |
| V^π(s) | state value | how good is s if I follow π? |
| Q^π(s,a) | action value | how good is it to do a in s, then follow π? |
| V\*, Q\* | optimal values | the same, with the best possible policy |

**Rule 4.** Reward = good now. Value = good in the long run. A square with reward 0 next to the goal has a high value.

**Rule 5.** If you know Q\*, you are done: π\*(s) = the action with the largest Q\*(s,a). With V\* alone, you also need the model P to look one step ahead.

## 5. The Bellman equations

**Idea.** The value of a place = what you get now + the discounted value of where you land.

```mermaid
flowchart TD
    s(("state s")) -->|"policy π chooses"| a1["action a1"]
    s --> a2["action a2"]
    a1 -->|"probability 0.8"| s1(("s'1"))
    a1 -->|"probability 0.2"| s2(("s'2"))
    a2 --> s3(("s'3"))
    s1 -.->|"r + γV(s'1)"| a1
    s2 -.->|"r + γV(s'2)"| a1
```

**The same idea with coins.** You pay 2 to enter a room. Then you get 10 half of the time and 0 the other half. The entrance is worth −2 + (0.5 × 10 + 0.5 × 0) = **3**. A Bellman equation is this calculation, repeated for every room.

Solid arrows: the world moves forward. Dotted arrows: value flows **backward**.

```
Expectation:  V^π(s)  = Σ_a π(a|s) · Σ_s' P(s'|s,a) · [ R + γ·V^π(s') ]
Optimality:   Q*(s,a) = Σ_s' P(s'|s,a) · [ R + γ·max_a' Q*(s',a') ]
```

**Read the first line aloud, from right to left:**

1. [ R + γ·V(s') ]: what I get now, plus the discounted value of the place where I land.
2. Σ_s' P(s'|s,a): I do not know where I land, so I average over the places.
3. Σ_a π(a|s): I do not always pick the same action, so I average over the actions.

In the second line, the action a is already chosen, so one average disappears. After that, "max" replaces "average": I play my best action.

- **Σ_a π(a|s)**: average over the actions your policy may pick.
- **Σ_s' P(s'|s,a)**: average over the places you may land.
- **max_a'**: from the next state on, take the best action.

**Rule 6.** Expectation = average over your policy. Optimality = take the best action.

**Example.** Action a lands in s1 with probability 0.8 (reward 0, V = 1) and in s2 with probability 0.2 (reward −1, V = 0). γ = 0.9.

1. Branch s1: 0.8 × (0 + 0.9 × 1) = 0.72
2. Branch s2: 0.2 × (−1 + 0.9 × 0) = −0.20
3. Q(s,a) = 0.72 − 0.20 = **0.52**

**Where it comes from.** Take the expected value of G_t = r_(t+1) + γG_(t+1). The Markov property lets you replace "expected G_(t+1)" by the value of s'.

```mermaid
flowchart LR
    B["Bellman equation"] --> Q{"Do you know P and R?"}
    Q -- yes --> DP["Iterate it directly<br/>Dynamic programming (02)"]
    Q -- no --> S["Replace the average by samples<br/>Monte Carlo (03), TD (04, 05)"]
```

## 6. Running example: MountainCar

Physics of one step, read from the gymnasium 1.4.0 source:

```
v' = clip( v + (a − 1)·0.001 − 0.0025·cos(3x),  −0.07, 0.07 )
x' = clip( x + v',  −1.2, 0.6 )          if x' = −1.2 and v' < 0, then v' = 0
terminated  ⇔  x' ≥ 0.5 and v' ≥ 0
start: x uniform in [−0.6, −0.4], v = 0
```

![The valley, and the speed change from gravity compared with the engine](../assets/01-valley-and-force.png)

**Rule 7.** The engine (0.001) is weaker than gravity on the slope (up to 0.0025). Outside the orange band the engine loses.

Measured by simulation from x = −0.5:

| Controller | Result |
|---|---|
| always push right | never passes x = −0.267, even after 1,000 steps |
| push in the direction of motion | reaches the flag in 124 steps |

![Trajectories of the two controllers in the position-velocity plane](../assets/01-phase-plane.png)

**Read it:** the good controller goes far to the **left**, away from the goal, to gain energy. That detour is the whole difficulty of the task.

## 7. Traps

| Trap | Correction |
|---|---|
| "Q-values are probabilities" | they are expected returns; they can be −63 |
| giving the goal a value and also a reward | reward the transition into the goal; a terminal state has value 0 |
| a state without velocity | not Markov: add velocity, or stack several observations |
| "γ is part of the environment" | Gymnasium does not define it; you choose and justify it |

## 8. Robotics link

- **State design is sensor design.** A balancing robot needs angle *and* angular velocity. An IMU gives both.
- **Choose γ from physics.** At 50 Hz, γ = 0.99 plans about 100 steps = 2 s ahead. For a 10 s plan you need 500 steps, so γ ≈ 0.998.

## 9. Exercises

1. State s: `a1` gives 1 and ends. `a2` gives 0 and goes to s2 with V\*(s2) = 2. For which γ is `a2` better?
2. π picks right with 0.7 and down with 0.3. Q(right) = 0.6, Q(down) = 0.2. Compute V(s).
3. From x = −0.5, v = 0, push right once. Compute v' and x' (cos(−1.5) = 0.0707).
4. A control loop runs at 20 Hz and must plan 5 s ahead. Which γ?

<details><summary>Answers</summary>

1. 2γ > 1, so γ > 0.5.
2. 0.7 × 0.6 + 0.3 × 0.2 = 0.48.
3. v' = 0.001 − 0.0025 × 0.0707 = 0.000823; x' = −0.499177. The car moves right, but later stalls at x = −0.267.
4. 100 steps, so 1/(1 − γ) = 100 and γ = 0.99.
</details>

## Cheat sheet

- MDP = (S, A, P, R, γ). Markov = the present is enough.
- G_t = r_(t+1) + γG_(t+1).
- Horizon ≈ 1/(1 − γ).
- Best policy = argmax of Q\*.
- Expectation averages; optimality takes the max.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), chapter 3 · gymnasium 1.4.0 source, `mountain_car.py`

**Next:** [02 — Dynamic programming](02-dynamic-programming.md)
