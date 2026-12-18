# Part 2 — The MountainCar paper project (hub)

**Graded project, ML avancée.** Tabular Q-learning on MountainCar-v0. Reference paper: Chavali, Kandavalli, T M and Amudha, *Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization*, IEEE MysuruCon 2022, DOI 10.1109/MysuruCon55714.2022.9972352. Due around 28 Dec 2026 (confirm the date with Mme Ben Smida; also confirm solo or group).

**Rules for this project:** you write all the code yourself. The course explains, plans and reviews; it never gives the solution. The skeletons with `___` blanks in 04-09 are exercises, not project code.

**Three goals, in order:**
1. **Understand** the paper: every claim, every equation, every gap.
2. **Reproduce** it under a defined protocol (your code, several seeds, greedy evaluation).
3. **Go further:** turn it into a stronger paper ([09i](09i-next-level-paper.md)).

---

## 1. The paper, section by section, and where the course covers it

Read the paper with this table open. Each row tells you which page explains that part, and which page criticises it.

| Paper section | What it says | Learn it in | Critique in |
|---|---|---|---|
| Abstract | "novel algorithm", score close to −110, "memory and time efficient" vs SARSA | [09b](09b-theory-for-the-project.md) §3 | [09a](09a-paper-analysis-and-strategy.md) §2.1, problems 8-9 |
| I. Introduction | RL agents, OpenAI Gym, MountainCar as a momentum task | [00](../1-foundations/00-gymnasium.md), [01](../1-foundations/01-mdp-bellman.md) | [09a](09a-paper-analysis-and-strategy.md) §2.2 problem 5 |
| II. Literature review | RPCL, Viterbi, eye gaze, TAMER (mostly off-topic) | [09e](09e-related-implementations.md), [09h](09h-research-update-2026-12-14.md) | [09a](09a-paper-analysis-and-strategy.md) problem 12 |
| III.A Environment | state (x, v), 3 actions, bounds | [00](../1-foundations/00-gymnasium.md) §6, [09b](09b-theory-for-the-project.md) §1 | [09a](09a-paper-analysis-and-strategy.md) problem 5 (start 0.521, end condition) |
| III.B Values and rewards | "reward the energy it accumulates" | [09d](09d-reward-shaping.md) | [09a](09a-paper-analysis-and-strategy.md) problem 6 (never defined) |
| IV.A Q-learning | off-policy, Q-table, "probabilities" | [04](../1-foundations/04-q-learning.md), [05](../1-foundations/05-td-control.md), [09b](09b-theory-for-the-project.md) §3 | [09a](09a-paper-analysis-and-strategy.md) problem 4 |
| IV.A-B Discretization | rounding ×10/×100 **and** N = 12 bins | [08](08-discretization-tile-coding.md), [09b](09b-theory-for-the-project.md) §4-5 | [09a](09a-paper-analysis-and-strategy.md) problem 2 |
| IV.B "decay" of α | α should decrease, formula missing | [05](../1-foundations/05-td-control.md) §1.6, [09b](09b-theory-for-the-project.md) §8 | [09a](09a-paper-analysis-and-strategy.md) problem 1 |
| IV.C ε and Eq. (1) | ε-greedy; Eq. (1) without α | [01](../1-foundations/01-mdp-bellman.md), [04](../1-foundations/04-q-learning.md), [09b](09b-theory-for-the-project.md) §6 | [09a](09a-paper-analysis-and-strategy.md) problem 3 |
| V. Results, Table II | 5 configs, one run each, best −108 | [06](../1-foundations/06-evaluation.md), [09c](09c-architecture-roadmap-evaluation.md) part III | [09a](09a-paper-analysis-and-strategy.md) problems 7, 8, 10 |
| V. Table III | qualitative memory / speed vs SARSA | [05](../1-foundations/05-td-control.md) §1.7, [09c](09c-architecture-roadmap-evaluation.md) E7 | [09a](09a-paper-analysis-and-strategy.md) problem 9 |
| VI. Future work | "TD3", PPO | [13](../3-beyond-tables/13-ppo-sac.md), [09g](09g-future-path.md) | [09a](09a-paper-analysis-and-strategy.md) problem 11 |

## 2. Pages in this part, in reading order

| Step | Page | What you get | Time |
|---|---|---|---|
| 1 | [08 — Discretization and tile coding](08-discretization-tile-coding.md) | turning (x, v) into a table; tile coding in practice | 2.5 h |
| 2 | [09 — Project guide](09-mountaincar-project.md) | missions, convergence limits, hypotheses H0-H2, H-A, H-B | 2 h |
| 3 | [09a — Paper analysis and strategy](09a-paper-analysis-and-strategy.md) | the paper's 12 problems, comparative study, strategy | 1 h |
| 4 | [09b — Theory for the project](09b-theory-for-the-project.md) | every equation applied to MountainCar, oral self-check | 2 h |
| 5 | [09c — Architecture, roadmap, evaluation plan](09c-architecture-roadmap-evaluation.md) | what to build, in which order, how to prove it works | 1 h, then reference |
| 6 | [09d — Reward shaping](09d-reward-shaping.md) | improvement A: theorem, energy potential, worked example | 2 h |
| 7 | [09e — Related implementations](09e-related-implementations.md) | what GitHub and the literature report; how you compare | 1 h |
| 8 | [09h — Research update, 14 Dec](09h-research-update-2026-12-14.md) | new papers, forum pitfalls, new GitHub data points | 45 min |
| 9 | [09i — Taking the paper to another level](09i-next-level-paper.md) | the upgraded paper: contributions, extra experiments, structure | 1.5 h |
| 10 | [09f — Report and defence](09f-report-and-defence.md) | the 9 report sections and the oral questions | reference |
| 11 | [09g — Where this project can lead](09g-future-path.md) | extensions, robotics path | after the grade |

Foundations you will need: [01](../1-foundations/01-mdp-bellman.md), [04](../1-foundations/04-q-learning.md), [05](../1-foundations/05-td-control.md), [06](../1-foundations/06-evaluation.md).

## 3. Status (13 Dec 2026)

| Done | Next | Later |
|---|---|---|
| Random agent; paper spec with gaps (`projects/01-mountaincar-qlearning/notes.md`); paper analysis, theory, plan (09a-09c); improvements chosen: A shaping, B tile coding | Your own agent + tests, Table II runs, shaping (09c roadmap stages 0-5) | Tile coding (stage 6), analysis, report (09f), upgraded paper (09i) |

## 4. Mandatory vs optional

| Mandatory (assignment) | Your chosen improvements | Optional |
|---|---|---|
| Tabular Q-learning on MountainCar-v0; discretization explained; cumulative reward, episodes, convergence, learning curves; justified hyperparameters; reproducible code; 9-section report | A: potential-based reward shaping (09d). B: tile coding (08 §1.5, 09b §5) | SARSA check of Table III (05 §1.7); bins sweep beyond H1; the extra experiments of 09i; anything in 09g |

## 5. The one-page plan

1. Write hypotheses H0, H1, H2, H-A, H-B in `notes.md` (09c §9).
2. Build the agent stage by stage, tests first (09c §4, part II).
3. Reproduce Table II: 5 configs × 10 seeds × 50k episodes, greedy evaluation on fixed seeds (09c §5-8).
4. Shaping runs (09d), then tile coding runs with a fair α sweep (09c E5a).
5. Analysis with bootstrap CIs and permutation tests (06 §1.7), figures F1-F11.
6. Report and oral (09f).
7. If time allows: the extra experiments and the paper structure of 09i.

**Back:** [course map](../README.md) · [roadmap](../ROADMAP.md)
