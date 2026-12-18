# Reinforcement learning: from zero to robots

> **Goal:** understand RL well enough to build every practical yourself: first MountainCar, then motors, IoT nodes and robots.
> **This course contains no solution code.** It gives theory, hand calculations, build steps, checks and reference results.
> **Weak in maths or physics?** Start with Part 0. It assumes only addition and multiplication.

```mermaid
flowchart LR
    P0["Part 0<br/>Maths and physics"] --> P1["Part 1<br/>Foundations"]
    P1 --> P2["Part 2<br/>MountainCar project"]
    P1 --> P4["Part 4<br/>Embedded, IoT, robotics"]
    P1 --> P3["Part 3<br/>Neural networks"]
    P3 --> P4
```

## Part 0: before everything

| # | Chapter | Question |
|---|---|---|
| 0a | [Maths from zero](0-prerequisites/0a-maths-for-rl.md) | what do Σ, γ, E[·] and argmax mean? |
| 0b | [Physics and mechanics](0-prerequisites/0b-physics-mechanics.md) | what makes a car, a pendulum or a motor move? |
| 0c | [Maths for neural networks](0-prerequisites/0c-maths-for-neural-networks.md) | gradients, matrices, Gaussians (before chapter 10) |

## Part 1: foundations

| # | Chapter | Question |
|---|---|---|
| 00 | [Gymnasium](1-foundations/00-gymnasium.md) | how does an agent talk to an environment? |
| 01 | [MDP and Bellman](1-foundations/01-mdp-bellman.md) | what is the value of a state? |
| 02 | [Dynamic programming](1-foundations/02-dynamic-programming.md) | what if you know the rules of the world? |
| 03 | [Monte Carlo](1-foundations/03-monte-carlo.md) | how do you learn from full episodes? |
| 04 | [Q-learning](1-foundations/04-q-learning.md) | how do you learn at each step? |
| 05 | [The TD family](1-foundations/05-td-control.md) | SARSA or Q-learning? does it converge? |
| 05b | [Non-Markov states, bootstrapping, bias](1-foundations/05b-markov-bootstrapping-bias.md) | what do these three words really mean? |
| 06 | [Evaluation](1-foundations/06-evaluation.md) | how do you prove that it learned? |
| 07 | [Review](1-foundations/07-exam-question-bank.md) | what must you remember? |
| 07b | [FrozenLake lab](1-foundations/07b-tp-prep-2026-11-25.md) | a first complete study |

## Part 2: the MountainCar project

Start at the **[project hub](2-mountaincar-paper/README.md)**. Plan: **[ROADMAP](ROADMAP.md)**.

## Part 3: neural networks

| # | Chapter | Question |
|---|---|---|
| 10 | [Beyond tables](3-beyond-tables/10-beyond-tables.md) | too many states? |
| 11 | [DQN](3-beyond-tables/11-dqn.md) | Q-learning with a network? |
| 12 | [Policy gradients](3-beyond-tables/12-policy-gradients.md) | learn the action directly? |
| 13 | [PPO and SAC](3-beyond-tables/13-ppo-sac.md) | which algorithm for a robot? |
| 14 | [Sim-to-real](3-beyond-tables/14-sim-to-real.md) | why does the real robot fail? |
| 15 | [Reading and research](3-beyond-tables/15-reading-and-research.md) | what next? |

## Part 4: embedded, IoT, robotics

| # | Chapter | Question |
|---|---|---|
| 16 | [Control and RL](4-embedded-iot-robotics/16-control-and-rl.md) | PID or RL? what does a delay do? |
| 17 | [Policy on a microcontroller](4-embedded-iot-robotics/17-policy-on-microcontroller.md) | does it fit, and is it on time? |
| 18 | [RL for IoT](4-embedded-iot-robotics/18-rl-for-iot.md) | which channel, how much energy? |
| 19 | [Safe RL on hardware](4-embedded-iot-robotics/19-safe-rl-on-hardware.md) | how do you avoid breaking it? |
| 20 | [Build projects](4-embedded-iot-robotics/20-build-projects.md) | what do you build, in which order? |

## Shortest paths

| You want | Read |
|---|---|
| to finish the MountainCar project | 0a, 0b, 00, 01, 04, 05b, 06, then the hub |
| a motor that learns | 0a, 0b, 04, 16, 19, 20 (project B) |
| a smart IoT node | 0a, 04, 18, 20 (project C) |
| a walking or balancing robot | everything, in order |

## Which method?

```mermaid
flowchart TD
    A{"Do decisions change<br/>the future state?"} -- no --> B["Bandit: 18"]
    A -- yes --> C{"Do you know the model,<br/>and is it small?"}
    C -- yes --> D["Dynamic programming: 02"]
    C -- no --> E{"Few states?"}
    E -- yes --> F["Q-learning or SARSA: 04, 05"]
    E -- no --> G{"Continuous commands?"}
    G -- no --> H["Tile coding or DQN: 08, 11"]
    G -- yes --> I{"Cheap simulation?"}
    I -- yes --> J["PPO: 13"]
    I -- no --> K["SAC: 13"]
```

## How to study a chapter

1. Read the intuition. Say it aloud in your own words.
2. Redo each example on paper **without** looking.
3. Build the practical. Use the checks, one step at a time.
4. Compare with the reference results. Explain every difference.
5. Answer "Check yourself". Only then open the answers.

**Where the numbers come from.** Results marked as reference were measured with gymnasium 1.4.0. The scripts are in [`archive/course-code/`](../archive/course-code/). They contain solutions: open them only after your own build works. Values marked "illustrative" or "estimate" are not measurements.
