# Part 4 — RL for embedded systems, IoT and robotics

> **Goal:** take the theory of Parts 1 to 3 to a motor, a battery-powered sensor and a robot.
> **You build everything.** Each chapter gives the theory, hand calculations, build steps, checks and reference results.

```mermaid
flowchart LR
    P["0b Physics"] --> A["16 Control and RL"]
    Q["06 Q-learning"] --> A
    A --> B["17 Policy on a<br/>microcontroller"]
    Q --> C["18 RL for IoT"]
    A --> D["19 Safe RL<br/>on hardware"]
    B --> E["20 Projects"]
    C --> E
    D --> E
```

| # | Chapter | Question it answers |
|---|---|---|
| 16 | [Control and RL](16-control-and-rl.md) | PID or RL? What does a delay do? |
| 17 | [A policy on a microcontroller](17-policy-on-microcontroller.md) | Does it fit, and is it fast enough? |
| 18 | [RL for IoT](18-rl-for-iot.md) | Which radio channel? How often should a solar node measure? |
| 19 | [Safe RL on hardware](19-safe-rl-on-hardware.md) | How do you learn without breaking the robot? |
| 20 | [Build projects](20-build-projects.md) | What do you build, in which order, and how do you know it works? |

**Minimum before starting:** [0a](../0-prerequisites/0a-maths-for-rl.md), [0b](../0-prerequisites/0b-physics-mechanics.md) and [06](../1-foundations/06-sarsa-q-learning.md). You do not need deep learning for 16, 18 and most of 19.

**Back:** [course map](../README.md)
