# 02 — States, the Markov property and the MDP

> **Question:** what must the agent observe, and how do you write the whole problem down?
> **You need:** [01](01-bandits.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 4 and 5. **Physics:** [0b](../0-prerequisites/0b-physics-mechanics.md), sections 1 to 5.
> **New words in this chapter:** state, transition, Markov, non-Markov, MDP, return, discount factor, horizon.

## 1. What changes after bandits

In a bandit the situation is always the same. In MountainCar an action **changes the situation**, and the next reward depends on it.

**Definition.** The *state* $s$ is the description of the situation that the agent uses to choose its action.

**Definition.** A *transition* is one step: state $s$, action $a$, reward $r$, next state $s'$ (read "s prime").

```mermaid
flowchart LR
    S(("s")) -->|"action a"| E["environment"]
    E -->|"reward r"| S2(("s'"))
```

## 2. The Markov property

**Definition.** A state is *Markov* if the past adds nothing to the prediction of the future:

$$P(s_{t+1} \mid s_t, a_t) = P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0, a_0) \tag{1}$$

- $P(A \mid B)$: probability of $A$, given $B$. $t$: the step number.
- Left side: you know only the present. Right side: you know the whole history. Both predictions are equal.

**The test question.** "If somebody tells me more about the past, can I predict better?" If yes, the state is **not** Markov.

| State given to the agent | Markov? | Why |
|---|---|---|
| position **and** velocity of the car | yes | the physics uses nothing else |
| position of the car only | **no** | the velocity is missing |
| one photo of a moving ball | **no** | the photo does not show the direction |
| square number on slippery ice (FrozenLake) | yes | the result is random, but the past does not help to predict it |
| battery level of a solar node | **no** | the weather is missing |
| one failed login on a server | **no** | the number of recent failures is missing |

**Random does not mean non-Markov.** A dice is random, but the past throws do not help you to predict the next one.

## 3. A non-Markov state, with numbers

Give the MountainCar agent only the position $x$. Two cars are at the same place and both do nothing (action 1). The physics is in section 7.

| | Car A | Car B |
|---|---|---|
| real situation | $x = -0.5$, $v = +0.02$ | $x = -0.5$, $v = -0.02$ |
| what the agent sees | −0.5 | −0.5 |
| next velocity $v'$ | $0.02 - 0.000177 = 0.019823$ | $-0.02 - 0.000177 = -0.020177$ |
| next position $x'$ | **−0.4802** (goes right) | **−0.5202** (goes left) |

Same observation, same action, two different futures. The **previous** position would tell you the direction: the past helps, so $x$ alone is not Markov.

**Consequence.** The agent must give one answer to two different questions. Car A should push right and car B should push left, but the agent cannot tell them apart.

**How to repair it:** put the missing information into the state.

| Hidden information | Repair |
|---|---|
| velocity | add it, or keep the last two positions |
| commands still waiting (delay) | add them ([16](../4-embedded-iot-robotics/16-control-and-rl.md), section 5) |
| load, friction, weather | add a sensor, or a short history |
| number of failed logins | add a counter over the last minute |

A table with cells has the same problem, because a cell hides where you are inside it. You will see it in [08](../2-mountaincar-paper/08-discretization-tile-coding.md), section 3, after you know what a value is.

## 4. The MDP

**Definition.** A *Markov Decision Process* (MDP) describes a problem with Markov states by five elements $(S, A, P, R, \gamma)$.

| Symbol | Name | In plain words | MountainCar-v0 |
|---|---|---|---|
| $S$ | states | where you can be | (position $x$, velocity $v$) |
| $A$ | actions | what you can do | push left, nothing, push right |
| $P(s' \mid s, a)$ | transition probability | where you land next | the physics, no randomness |
| $R$ | reward | the score of one step | −1 per step |
| $\gamma$ (gamma) | discount factor | how much the future counts, from 0 to 1 | **your choice** |

A bandit is an MDP with one state.

## 5. The return

You do not want the best next reward. You want the best **total**.

**Definition.** The *return* $G_t$ is the total discounted reward after time $t$:

$$G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2\, r_{t+3} + \dots \tag{2}$$

**Derivation of the recursive form.** Take $\gamma$ out of every term after the first:

$$G_t = r_{t+1} + \gamma\,(r_{t+2} + \gamma\, r_{t+3} + \dots) = r_{t+1} + \gamma\, G_{t+1} \tag{3}$$

Every algorithm of this course comes from equation (3).

**Example.** Rewards 0, 0, 0, 1 and $\gamma = 0.9$. Work backward:

1. $G_3 = 1$
2. $G_2 = 0 + 0.9 \times 1 = 0.9$
3. $G_1 = 0 + 0.9 \times 0.9 = 0.81$
4. $G_0 = 0 + 0.9 \times 0.81 =$ **0.729**

A reward of 1 that is three steps away is worth 0.729 today.

## 6. The discount factor sets the horizon

In MountainCar every step costs −1. If the flag is $T$ steps away, the return is $-(1 + \gamma + \dots + \gamma^{T-1})$. With the sum formula of [0a](../0-prerequisites/0a-maths-for-rl.md), section 4:

$$G = -\frac{1 - \gamma^T}{1 - \gamma} \tag{4}$$

| Steps $T$ to the flag | $\gamma = 0.99$ | $\gamma = 0.9$ | $\gamma = 0.55$ |
|---|---|---|---|
| 1 | −1.00 | −1.00 | −1.00 |
| 10 | −9.56 | −6.51 | −2.22 |
| 50 | −39.50 | −9.95 | −2.22 |
| 100 | −63.40 | −10.00 | −2.22 |
| 200 | −86.60 | −10.00 | −2.22 |

![Return against the distance to the flag, for three discount factors](../assets/01-gamma-horizon.png)

Where the curve is flat, the agent cannot tell "near" from "far". With $\gamma = 0.55$ this happens after about 10 steps.

**Rule (horizon).** The agent plans about $1/(1-\gamma)$ steps ahead: 100 steps for 0.99, 10 for 0.9, about 2 for 0.55.

**Trap.** $\gamma = 1$ is fine only if every episode ends. Without an end, the sum can be infinite.

## 7. Running example: MountainCar

Physics of one step, read from the gymnasium 1.4.0 source:

$$v' = \mathrm{clip}\big(v + 0.001\,(a-1) - 0.0025\cos(3x),\; -0.07,\; 0.07\big) \tag{5}$$

$$x' = \mathrm{clip}\big(x + v',\; -1.2,\; 0.6\big) \tag{6}$$

- If $x' = -1.2$ and $v' < 0$, then $v' = 0$: the left wall stops the car.
- The flag is reached (`terminated`) when $x' \ge 0.5$ and $v' \ge 0$.
- Start: $x$ uniform in $[-0.6, -0.4]$, $v = 0$.

![The valley, and the speed change from gravity compared with the engine](../assets/01-valley-and-force.png)

The engine (0.001) is weaker than gravity on the slope (up to 0.0025). Measured by simulation from $x = -0.5$:

| Controller | Result |
|---|---|
| always push right | never passes $x = -0.267$, even after 1,000 steps |
| push in the direction of motion, and right when $v = 0$ | reaches the flag in 124 steps (167 if it pushes left at $v = 0$) |

![Trajectories of the two controllers in the position-velocity plane](../assets/01-phase-plane.png)

The good controller first goes far to the **left**, away from the goal, to gain energy. That detour is the difficulty of the task.

## 8. Traps

| Trap | Correction |
|---|---|
| a state without velocity | not Markov: add velocity, or stack several observations |
| "the environment is random, so it is not Markov" | only the usefulness of the **past** decides |
| "γ is part of the environment" | Gymnasium does not define it; you choose and justify it |

## 9. Link to your projects

- **Robotics.** State design is sensor design. A balancing robot needs the angle and the angular velocity; an IMU gives both.
- **Choose γ from the time scale.** At 50 Hz, $\gamma = 0.99$ plans about 100 steps = 2 s ahead. A 10 s plan needs 500 steps, so $\gamma \approx 0.998$.
- **IoT and cybersecurity.** The sensors, or the logs, almost never show everything. Ask the test question of section 2 before you choose an algorithm.

## 10. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | a function: list of rewards and $\gamma$ → return, from the last reward to the first | 0, 0, 0, 1 with 0.9 → 0.729 |
| 2 | the same function on 100 rewards of −1 with 0.99 | −63.397 |
| 3 | equations (5) and (6) | the two cars of section 3 |

## 11. Exercises

1. A robot sees its wheel angle but not its wheel speed. Is the state Markov?
2. From $x = -0.5$, $v = 0$, push right once. Compute $v'$ and $x'$ ($\cos(-1.5) = 0.0707$).
3. A control loop runs at 20 Hz and must plan 5 s ahead. Which $\gamma$?
4. Rewards 0, 0, 1 and $\gamma = 0.9$. $G_0$?

<details><summary>Answers</summary>

1. No. The speed changes the future, and the previous angle would reveal it.
2. $v' = 0.001 - 0.0025 \times 0.0707 = 0.000823$; $x' = -0.499177$.
3. 100 steps, so $1/(1-\gamma) = 100$ and $\gamma = 0.99$.
4. $0.9^2 = 0.81$.
</details>

## Recap

- Markov = the present is enough to predict. Not Markov = the past would still help.
- MDP = $(S, A, P, R, \gamma)$.
- $G_t = r_{t+1} + \gamma\, G_{t+1}$.
- Horizon ≈ $1/(1-\gamma)$.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), sections 3.1 to 3.4 · gymnasium 1.4.0 source, `mountain_car.py`

**Next:** [03 — Values and Bellman equations](03-values-bellman.md)
