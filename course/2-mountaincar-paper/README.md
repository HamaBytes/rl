# Part 2 — The MountainCar project (hub)

**University project.** Tabular Q-learning on MountainCar-v0, from Chavali et al., *Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization*, IEEE MysuruCon 2022 ([DOI](https://doi.org/10.1109/MysuruCon55714.2022.9972352)). Deliverables: Python code and a report in French. Planned date: about 28 Dec 2026, to confirm with Mme Ben Smida.

**Rule:** you write all the code. This course explains, plans and reviews.

```mermaid
flowchart LR
    A["1 Discretize<br/>08"] --> B["2 Train<br/>04, 09b"]
    B --> C["3 Reproduce<br/>Table II: 09, 09c"]
    C --> D["4 Analyse curves and<br/>convergence: 09j"]
    D --> E["5 Improve<br/>09d, 08"]
    E --> F["6 Report<br/>09f"]
```

## 1. Reading order

| Step | Page | You can then |
|---|---|---|
| 0 | [0b — Physics](../0-prerequisites/0b-physics-mechanics.md) | explain every term of the car's equation |
| 1 | [08 — Discretization and tile coding](08-discretization-tile-coding.md) | turn (x, v) into a cell |
| 2 | [09 — Project guide](09-mountaincar-project.md) | list the missions and hypotheses |
| 3 | [09a — Paper analysis](09a-paper-analysis-and-strategy.md) | criticise the paper with facts |
| 4 | [09b — Theory](09b-theory-for-the-project.md) | defend each formula |
| 4b | [09k — The schedule](09k-schedule.md) | write `schedule` and explain "decay" |
| 5 | [09c — Architecture and evaluation plan](09c-architecture-roadmap-evaluation.md) | build and test in the right order |
| 6 | **[09j — Read curves, reward and convergence](09j-reading-curves-convergence.md)** | write the analysis of the report |
| 7 | [09d — Reward shaping](09d-reward-shaping.md) | build improvement A |
| 8 | [09f — Report and defence](09f-report-and-defence.md) | write the nine sections |

Reference: [09e — implementations](09e-related-implementations.md) · [09h — research update](09h-research-update-2026-12-14.md) · [09i — next-level paper](09i-next-level-paper.md) · [09g — after the project](09g-future-path.md)

## 2. The paper, section by section

| Paper | Says | Learn it | Critique |
|---|---|---|---|
| Abstract, I | "novel", near −110 | [00](../1-foundations/00-gymnasium.md), [02](../1-foundations/02-states-markov-mdp.md) | [09a](09a-paper-analysis-and-strategy.md), problems 7 to 9 |
| II | off-topic references | [09e](09e-related-implementations.md), [09h](09h-research-update-2026-12-14.md) | problem 12 |
| III | environment, "energy" reward | [0b](../0-prerequisites/0b-physics-mechanics.md), [09d](09d-reward-shaping.md) | problems 5, 6 |
| IV.A-B | Q-learning, grid, "decay" | [06](../1-foundations/06-sarsa-q-learning.md), [08](08-discretization-tile-coding.md) | problems 1, 2, 4 |
| IV.C | ε-greedy, Eq. (1) | [01](../1-foundations/01-bandits.md) (ε-greedy), [03](../1-foundations/03-values-bellman.md) (Eq. 1) | problem 3 |
| V | Tables II and III, curves | [07](../1-foundations/07-evaluation.md), [09j](09j-reading-curves-convergence.md) | problems 7 to 10 |
| VI | "TD3" | [13](../3-beyond-tables/13-ppo-sac.md) | problem 11 |

## 3. Mandatory and optional

| Mandatory | Your improvements | Optional |
|---|---|---|
| tabular agent, discretization explained, Table II, cumulative reward, learning curves, convergence, report | A: shaping. B: tile coding | SARSA, experiments of 09i, policy on a chip ([20](../4-embedded-iot-robotics/20-build-projects.md), project A) |

**Back:** [course map](../README.md) · [roadmap](../ROADMAP.md)
