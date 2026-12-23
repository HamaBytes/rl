# Reinforcement learning: from zero to robots

> **Goal:** understand RL well enough to build every practical yourself: first MountainCar, then motors, IoT nodes, robots and the security of these systems.
> **This course contains no solution code.** It gives theory, hand calculations, build steps, checks and reference results.
> **Weak in maths or physics?** Start with Part 0. It assumes only addition and multiplication.

```mermaid
flowchart LR
    P0["Part 0<br/>Maths and physics"] --> P1["Part 1<br/>Foundations"]
    P1 --> P2["Part 2<br/>MountainCar project"]
    P1 --> P4["Part 4<br/>Embedded, IoT, robotics"]
    P1 --> P3["Part 3<br/>Neural networks"]
    P3 --> P4
    P1 --> P5["Part 5<br/>Cybersecurity, your projects"]
    P4 --> P5
    P5 --> P6["Part 6<br/>Crossover, startups"]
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
| 01 | [Bandits](1-foundations/01-bandits.md) | one situation: which action is best? |
| 02 | [States, Markov, MDP](1-foundations/02-states-markov-mdp.md) | what must the agent observe? |
| 03 | [Values and Bellman](1-foundations/03-values-bellman.md) | what is a good state? |
| 03b | [Dynamic programming](1-foundations/03b-dynamic-programming.md) | what if you know the rules of the world? |
| 04 | [Monte Carlo](1-foundations/04-monte-carlo.md) | how do you learn from full episodes? |
| 05 | [TD prediction](1-foundations/05-td-prediction.md) | how do you learn at each step? |
| 06 | [SARSA and Q-learning](1-foundations/06-sarsa-q-learning.md) | how do you learn to act? |
| 06b | [Convergence and choice](1-foundations/06b-convergence-and-choice.md) | when does it work, and which method? |
| 07 | [Evaluation](1-foundations/07-evaluation.md) | how do you prove that it learned? |
| 07b | [Review](1-foundations/07b-review.md) | what must you remember? |
| 07c | [FrozenLake lab](1-foundations/07c-frozenlake-lab.md) | a first complete study |

**Rule of this order (17 Dec 2026).** Each chapter lists its new words, and explains a word before it uses it:

| Word | Defined in | Needed by |
|---|---|---|
| step size, ε-greedy, bias, variance | 01 | 04, 05, 06 |
| Markov, return, γ | 02 | 03, 05, 08 |
| value, Bellman | 03 | everything after |
| bootstrapping | 03b, repeated in 05 | 05, 06, 08 |
| TD error | 05 | 06, 11, 12 |

**Old numbers, if your notes use them:** 01 → 02 and 03 · 02 → 03b · 03 → 04 · 04 → 06 · 05 → 05, 06 and 06b · 05b → 01, 02, 05 and 08 · 06 → 07 · 07 → 07b · 07b → 07c. Numbers 08 to 20 did not change. The old pages are in `archive/course/2026-12-17-before-reorder/`.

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

## Part 5: cybersecurity and your own projects

| # | Chapter | Question |
|---|---|---|
| 21 | [RL for cybersecurity](5-security-and-projects/21-rl-for-cybersecurity.md) | what if somebody wants your agent to fail? |
| 22 | [From the course to your own projects](5-security-and-projects/22-from-course-to-projects.md) | how do you find, choose and finish a project? |

## Part 6: crossover and startups

Start at the **[Part 6 hub](6-crossover-and-startups/README.md)**. Read it after the report.

| # | Chapter | Question |
|---|---|---|
| 23 | [The new engineering world](6-crossover-and-startups/23-the-new-engineering-world.md) | what is changing, and where does RL fit? |
| 24 | [From idea to startup](6-crossover-and-startups/24-from-idea-to-startup.md) | how do you find out if anyone will pay? |
| 25 | [Idea bank and council verdict](6-crossover-and-startups/25-idea-bank.md) | which first startup, and what first step? |

## Shortest paths

| You want | Read |
|---|---|
| to finish the MountainCar project | 00, 01, 02, 03, 05, 06, 07, 08, then the hub; 0a and 0b when a symbol blocks you |
| a smart IoT node | 01, 02, 03, 05, 06, then 18, 17, 20 (project C) |
| a motor that learns | 0b, 01, 02, 03, 05, 06, then 16, 19, 20 (project B) |
| a walking or balancing robot | everything, in order |
| RL for cybersecurity | 01, 02, 03, 03b, then 21; 18 (section 7) and 17 (section 9) |
| a project that joins IoT, robotics methods and security | 01, 17, 18, 21, then 22 (project E) |
| better study habits, today | 22, section 5 |
| a startup at the crossing of RL, IoT and security | 22, then 23, 24, 25 |

## Which method?

```mermaid
flowchart TD
    A{"Do decisions change<br/>the future state?"} -- no --> B["Bandit: 01, 18"]
    A -- yes --> C{"Do you know the model,<br/>and is it small?"}
    C -- yes --> D["Dynamic programming: 03b"]
    C -- no --> E{"Few states?"}
    E -- yes --> F["Q-learning or SARSA: 06"]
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
