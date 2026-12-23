# 00 — Gymnasium: the agent-environment loop

> **Question:** how does an agent talk to an environment in code?
> **You need:** Python, numpy. New to maths or physics? Read [0a](../0-prerequisites/0a-maths-for-rl.md) and [0b](../0-prerequisites/0b-physics-mechanics.md) first. **Facts checked on:** gymnasium 1.4.0, the version locked in `uv.lock`.

## 1. The loop

**Definition.** Reinforcement learning (RL) = an agent learns, by trial and error, which actions collect the most reward.

```mermaid
sequenceDiagram
    participant A as Agent
    participant E as Environment
    E->>A: reset() gives the first observation
    loop until terminated or truncated
        A->>E: step(action)
        E->>A: observation, reward, terminated, truncated, info
    end
```

**Rule 1.** Every Gymnasium environment has the same interface. One loop works for FrozenLake, MountainCar or a simulated robot.

| Call | What it does | Returns |
|---|---|---|
| `gym.make(id, render_mode=None)` | creates the environment | `env` |
| `env.reset(seed=None)` | starts an episode | `(observation, info)` |
| `env.step(action)` | advances one step | `(observation, reward, terminated, truncated, info)` |
| `env.close()` | frees resources | nothing |

## 2. The two ways an episode ends

**Rule 2.** `terminated` = the task itself ended. `truncated` = something outside the task cut it, usually a step limit.

```mermaid
flowchart TD
    S["step(action)"] --> Q1{"Did the task end?<br/>goal, hole, crash"}
    Q1 -- yes --> T["terminated = True<br/>no future reward"]
    Q1 -- no --> Q2{"Step limit reached?"}
    Q2 -- yes --> U["truncated = True<br/>the state still had a future"]
    Q2 -- no --> C["continue the episode"]
```

| In MountainCar-v0 | Flag |
|---|---|
| the car reaches the flag | `terminated` |
| 200 steps pass without the flag | `truncated` |
| the flag is reached exactly at step 200 | **both** are `True`: it is a success |

The last row comes from the `TimeLimit` wrapper: it sets `truncated` at step 200 without looking at `terminated` (gymnasium 1.4.0 source, checked on 23 Dec 2026). So count successes with `terminated`, never with "not truncated".

**Why it matters.** The agent must treat the two cases differently ([05](05-td-prediction.md), section 4).

## 3. Spaces

**Rule 3.** A table with one row per state needs countable states. `Discrete` is countable, `Box` is not.

| Space | Meaning | Example |
|---|---|---|
| `Discrete(n)` | one integer in 0 … n−1 | FrozenLake squares, MountainCar actions |
| `Box(low, high, shape)` | real numbers within bounds | MountainCar position and velocity |
| `MultiDiscrete([...])` | several discrete choices | a gamepad |
| `MultiBinary(n)` | n on/off switches | a relay board |

## 4. Environments used in this course

Values read from the registry with `gym.spec(id)`.

| ID | States | Actions | Step limit | Reward threshold |
|---|---|---|---|---|
| `FrozenLake-v1` (4×4) | 16 | 4 | 100 | 0.70 |
| `CliffWalking-v1` | 48 | 4 | none | none |
| `CartPole-v1` | 4 real numbers | 2 | 500 | 475 |
| `MountainCar-v0` | 2 real numbers | 3 | 200 | −110 |
| `MountainCarContinuous-v0` | 2 real numbers | 1 real number | 999 | 90 |
| `Pendulum-v1` | 3 real numbers | 1 real number | 200 | none |

Robot locomotion uses MuJoCo: `Hopper-v5`, `Walker2d-v5`, `Ant-v5`, `Humanoid-v5` (extra install).

## 5. Wrappers

**Rule 4.** A wrapper changes an environment without editing its code. Wrappers stack.

```mermaid
flowchart LR
    A[Agent] <--> T["TimeLimit<br/>sets truncated"] <--> O["OrderEnforcing<br/>reset before step"] <--> P["PassiveEnvChecker<br/>checks your actions"] <--> E["MountainCarEnv<br/>the physics"]
```

This is the real stack printed by `print(gym.make("MountainCar-v0"))`. `env.unwrapped` gives the innermost environment.

## 6. Build it yourself: one random episode (CartPole-v1)

| Step | Do | Detail that people forget |
|---|---|---|
| 1 | make the environment | no `render_mode`: it is the fastest, use it to train |
| 2 | seed the action space | random actions have their own generator |
| 3 | reset once with a seed | it fixes the start state |
| 4 | repeat: choose, step, add the reward | keep the five returned values apart |
| 5 | stop when `terminated or truncated` | either flag ends the episode |

**Check your build.** With seed 42 for both generators, the first episode lasts **30** steps on gymnasium 1.4.0. Over 1,000 random episodes the mean is **21.9**. That mean is the baseline to beat.

## 7. Traps

| Trap | Effect | Rule |
|---|---|---|
| `while not terminated` | the loop ignores the time limit | stop on `terminated or truncated` |
| `render_mode="human"` during training | very slow | render only to watch |
| `reset(seed=0)` every episode | the same start state forever | seed the first `reset` only |
| seeding only `reset` | `action_space.sample()` still differs between runs | also call `env.action_space.seed(...)` |

## 8. Robotics link

A real robot fits the same interface: `step()` sends a motor command, waits one control period, then reads the sensors. `reset()` puts the robot back at its start pose. A fall sets `terminated`; the end of a timed trial sets `truncated`.

## 9. Exercises

1. Write the loop for MountainCar-v0 with random actions, 10 episodes. What total reward do you get each time?
2. Which environments of section 4 fit directly in a table with one row per state?
3. A drone's battery timer ends a training flight after 60 s. Is it `terminated` or `truncated`?

<details><summary>Answers</summary>

1. −200 each time. In a check with 2,000 random episodes, the flag was reached **0** times; the furthest position was −0.156.
2. FrozenLake (16 × 4) and CliffWalking (48 × 4). The others have real-valued states.
3. `truncated` if the timer is only a training convenience. `terminated` if running out of battery is part of the task.
</details>

## Cheat sheet

- `reset` → 2 values. `step` → 5 values.
- `terminated` = real end. `truncated` = cut from outside.
- `Discrete` → table. `Box` → discretize ([08](../2-mountaincar-paper/08-discretization-tile-coding.md)) or approximate ([10](../3-beyond-tables/10-beyond-tables.md)).

**Sources:** gymnasium 1.4.0 source code and registry, read locally · [Gymnasium documentation](https://gymnasium.farama.org/)

**Next:** [01 — Bandits: learning with a single situation](01-bandits.md)
