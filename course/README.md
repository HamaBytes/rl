# Reinforcement Learning: one course, one path

*Restructured 13 Dec 2026 around your graded MountainCar project. Reorganised 14 Dec 2026 into three part folders (chapter numbers unchanged, so references like "09b §7" still work); added 09h (research update) and 09i (taking the paper further). Nothing was deleted: earlier versions are in the repository's [archive/course/](../archive/course/) folder (2026-11-24 and 2026-12-13).*

**What this is:** one path from "what is an environment" to "RL on a real robot", as numbered chapters in one folder. It covers your class (Chapitre 5, B. Rym: the two slide decks and the FrozenLake docx), your graded MountainCar project (ML avancée, due ~28 Dec), and the material for robotics after the exams.

**How to use it:** you write all the code. Each module gives the ideas, a worked example, a code skeleton with `___` blanks, exercises and a closed-book self-check. Answers are at the very end of each module. Look at them only after you've tried.

**Language:** English text, with the French terms your exam and report use in *italics*.

---

## Chapter map (one folder per part, chapters in reading order)

| Range | Folder | Part | When |
|---|---|---|---|
| 00-07 | [1-foundations/](1-foundations/) | Foundations and class | before the exams (7-16 Jan) |
| 08, 09, 09a-09i | [2-mountaincar-paper/](2-mountaincar-paper/README.md) | Your graded MountainCar project, built around the paper | now, due ~28 Dec |
| 10-15 | [3-beyond-tables/](3-beyond-tables/) | Beyond class, toward robotics | after 16 Jan |

You are working on the project: follow **[ROADMAP.md](ROADMAP.md)** (day-by-day plan to submission, exams and after) and the **[project hub](2-mountaincar-paper/README.md)**.

---

## The path

### Part 1 — Foundations and class (finish before exams, 7-16 Jan)

| # | Module | Class slides | Time (GUESS) | Project link (section 6 of each) |
|---|---|---|---|---|
| 00 | [Gymnasium: the agent-environment loop](1-foundations/00-gymnasium.md) | (tools) | 1 h | MountainCar-v0 facts, seeding |
| 01 | [MDP, return, Bellman equations](1-foundations/01-mdp-bellman.md) | 1-21 | 2.5 h | Q* in MountainCar, horizon, why γ = 0.55 fails |
| 02 | [Dynamic programming](1-foundations/02-dynamic-programming.md) | 22-31 | 3 h | value iteration on your grid (optional extension) |
| 03 | [Monte Carlo](1-foundations/03-monte-carlo.md) | 32-43 | 2.5 h | why MC fails on MountainCar |
| 04 | [Q-learning step by step](1-foundations/04-q-learning.md) | 44-57 + docx | 2.5 h | update rule, truncated vs terminated, Q ∈ [−100, 0] |
| 05 | [The TD family: TD(0), SARSA, Expected SARSA, convergence](1-foundations/05-td-control.md) | 44-57 | 3 h | "decay" as a step-size schedule, SARSA vs Q-learning here |
| 06 | [Evaluating an agent](1-foundations/06-evaluation.md) | docx part 3 | 2.5 h | MountainCar metrics, bootstrap CI, permutation test |
| 07 | [Exam question bank](1-foundations/07-exam-question-bank.md) | all | 1.5 h per pass | 7 MountainCar oral questions |

Also: [TP prep sheet, 25 Nov](1-foundations/07b-tp-prep-2026-11-25.md).

### Part 2 — Your graded MountainCar project (due ~28 Dec)

| # | Module | Time (GUESS) |
|---|---|---|
| 08 | [Continuous states: discretization and tile coding](2-mountaincar-paper/08-discretization-tile-coding.md) | 2.5 h |
| 09 | [Project guide: missions, convergence limits, hypotheses](2-mountaincar-paper/09-mountaincar-project.md) | 2 h |
| 09a | [Paper analysis and strategy](2-mountaincar-paper/09a-paper-analysis-and-strategy.md) | 1 h |
| 09b | [Theory for the project](2-mountaincar-paper/09b-theory-for-the-project.md) | 2 h |
| 09c | [Architecture, roadmap, evaluation plan, robotics extension](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) | 1 h, then reference |
| 09d | [Reward shaping (improvement A)](2-mountaincar-paper/09d-reward-shaping.md) | 2 h |
| 09e | [Related implementations (GitHub and literature)](2-mountaincar-paper/09e-related-implementations.md) | 1 h |
| 09h | [Research update, 14 Dec: new papers, forums, GitHub](2-mountaincar-paper/09h-research-update-2026-12-14.md) | 45 min |
| 09i | [Taking the paper to another level](2-mountaincar-paper/09i-next-level-paper.md) | 1.5 h |
| 09f | [Report and defence](2-mountaincar-paper/09f-report-and-defence.md) | reference |
| 09g | [Where this project can lead](2-mountaincar-paper/09g-future-path.md) | after the grade |

Part 2 builds on 00, 01, 04 and 06. **Start at the [Part 2 hub](2-mountaincar-paper/README.md)**: it maps each section of the paper to the pages that teach and critique it.

### Part 3 — Beyond class, toward robotics (after 16 Jan, no deadline)

| # | Module | Why it matters for you |
|---|---|---|
| 10 | [Beyond tables: n-step, traces, function approximation](3-beyond-tables/10-beyond-tables.md) | Tile coding (your improvement B) is already step one |
| 11 | [Deep Q-Networks (DQN)](3-beyond-tables/11-dqn.md) | First neural agent; tuned DQN settings for MountainCar exist |
| 12 | [Policy gradients and actor-critic](3-beyond-tables/12-policy-gradients.md) | Needed for continuous actions (motors) |
| 13 | [PPO and SAC for continuous control](3-beyond-tables/13-ppo-sac.md) | MountainCarContinuous; where TD3 really belongs |
| 14 | [RL for real robots: sim-to-real](3-beyond-tables/14-sim-to-real.md) | Embedded policy on an ESP32; ROS 2 path |
| 15 | [Reading list and research path](3-beyond-tables/15-reading-and-research.md) | Books, courses, papers, project ideas |

Rough size for Part 3: 6 to 10 hours per module. One module every 2 to 3 weeks alongside S2 is realistic; all of it in a month is not.

---

## MountainCar project hub

Moved on 14 Dec 2026 to **[2-mountaincar-paper/README.md](2-mountaincar-paper/README.md)**, with the same content (status, reading order, mandatory vs optional, one-page plan) plus a section-by-section map of the paper.

---

## Schedule

The full day-by-day plan (project, report, exams, after) is in **[ROADMAP.md](ROADMAP.md)**. Your Command Center workbook stays the master plan for all your courses.

---

## How every module is laid out

Same order everywhere, so you always know where to look:

1. **Header:** goal, what you need first, time, matching class slides.
2. **Concepts:** the ideas and formulas, numbered sections.
3. **Worked example:** one calculation done fully.
4. **Code:** a skeleton with `___` blanks for you to fill.
5. **Exercises:** E1, E2, ... by hand first, then code.
6. **Self-check:** closed book, answer in `notes.md`.
7. **Answers:** short answers to the exercises and self-check.
8. **Next:** the module that follows.

Modules 07 (question bank) and 15 (reading list) are reference pages and skip some of these sections. Project pages 09a-09i have no code skeletons at all: you design and write the project code yourself.

Every module from 00 to 14 now ends its concepts with a **"6. Your MountainCar project"** section (added 13 Dec 2026) that applies the module to the project.

---

## The one-line map of RL

```
Do you know the model (P, R)?
  yes → Dynamic programming (02)
  no  → learn from experience:
          wait for the end of the episode → Monte Carlo (03)
          update every step (bootstrap)   → TD: Q-learning (04), SARSA (05)
Continuous state?            → discretize or tile-code (08, project 09b)
Sparse reward?               → potential-based shaping (09d)
Too many states for a table? → function approximation (10) → DQN (11)
Continuous actions (motors)? → policy gradients (12) → PPO / SAC (13) → real robots (14)
```

## Tools

- Parts 1 and 2: `numpy`, `gymnasium` (1.4.0, locked in `uv.lock`), `matplotlib`. Nothing else: the project's statistics (bootstrap, permutation test) need only numpy.
- Part 3: add `torch` (from 11), then `stable-baselines3` and `gymnasium[mujoco]` (13). Your RTX 2060 desktop helps from 11 on; the laptop CPU is enough until 13.

## Notation used everywhere

| Symbol | Meaning |
|---|---|
| s, a, r, s' | state, action, reward, next state |
| π(a\|s) | policy: probability of action a in state s |
| G_t | return from time t |
| V(s), Q(s,a) | state value, action value |
| α, γ, ε | learning rate, discount factor, exploration rate |
| δ | TD error = target − current estimate |
| `terminated` / `truncated` | episode really ended / cut off by a time limit |

## About sources

Section titles of Sutton & Barto (2nd ed., free PDF on incompleteideas.net) and David Silver's UCL lectures were checked for the old courses. Anything marked *(unverified)* or *(check)* was written from memory: check it in the source before you quote it in a report.

The project pages (09a-09i) separate three kinds of sources: peer-reviewed work and textbooks (evidence), official documentation (facts about tools), and GitHub repositories or blogs (implementations, self-reported numbers). Only the first two support claims in your report.
