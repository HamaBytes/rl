# Complete roadmap: MountainCar project, exams, and after

*Written Sun 13 Dec 2026, 16:30 (Tunis). Times are estimates for you writing all the code yourself: adjust them after day 1. The project deadline (~28 Dec) and solo/group are still to be confirmed with Mme Ben Smida.*

## The big picture

| Phase | Dates | Goal | Chapters |
|---|---|---|---|
| 1. Build | Sun 13 - Wed 16 Dec | your own agent, tested; Table II reproduced; shaping and tile coding implemented | 04, 08, 09, 09b, 09c, 09d |
| 2. Experiment and analyse | Thu 17 - Fri 18 Dec | all runs done, figures, statistics, hypotheses accepted or rejected | 06, 09c part III |
| 3. Write | Sat 19 - Wed 23 Dec | the 9-section report in French | 09f, 09a, 09e |
| 4. Margin and oral | Thu 24 - Sun 27 Dec | buffer, oral practice, final PDF; optional Tier 2 of 09i | 09f §3, 07, 09i |
| 5. Submit | ~Mon 28 Dec | code + PDF | 09f §4 checklist |
| 6. Exams | 29 Dec - 16 Jan | class content, closed book | 00-07 |
| 7. After | from 17 Jan | robotics path, project extensions, upgraded paper (09i Tier 3) | 10-15, 09g, 09i |

## Phase 1 — Build (Sun 13 - Wed 16 Dec)

### Sun 13 Dec (rest of today, about 4 h)

| Time | Task | Read | Done when |
|---|---|---|---|
| 16:30-17:00 | Read the theory you need for the code | 09b §1-4, 04 §1.4 and §1.8 | you can write the update rule and the bin formula from memory |
| 17:00-17:20 | Write your 4 gap decisions in `notes.md`: meaning of "decay", score definition, budget (50k), seeds (10) | 09a §6, 05 §1.6 | one justification sentence each |
| 17:20-17:40 | Write hypotheses H0, H1, H2, H-A, H-B with rejection criteria in `notes.md` | 09c §9 | 5 hypotheses written **before** any run |
| 17:40-18:00 | Stage 0: `uv sync`, record Python/numpy/gymnasium versions | 09c part II | `import gymnasium` works |
| 18:00-21:00 | Stage 1: grid representation + its tests, ε-greedy with random ties, training loop with terminated/truncated, CSV log | 08 §1.2, 09c §3-4 | reproducibility test passes; 5k episodes of the paper baseline rise above −200 |

If stage 1 is not finished tonight, finish it tomorrow morning: it is the foundation of everything else.

### Mon 14 Dec

| Task | Done when |
|---|---|
| Stage 2: greedy evaluator, periodic evaluation inside training | "evaluation does not learn" test passes |
| Stage 3: experiment runner (configs × seeds, parallel, skips finished runs) | one command runs one config on 10 seeds |
| **Launch E0 (random) and E1 (Table II, 5 configs × 10 seeds × 50k)** | about 1.5 h on 4 cores (estimate; time one run first) |
| Stage 4 while it runs: aggregation, bootstrap CI, figures F1-F3 | table "your score vs the paper" exists |

### Tue 15 Dec

| Task | Read | Done when |
|---|---|---|
| Stage 5: shaping module (energy, potential, shaping term) + its tests | 09d | telescoping and flag tests pass |
| **Launch E4** (shaping, 3 values of c × 10 seeds) | 09c §8 | 30 runs finished |
| **Launch E2** (budget: 2 configs × 3 seeds × 200k) overnight | | 6 long runs finished |

### Wed 16 Dec

| Task | Read | Done when |
|---|---|---|
| Stage 6: tile coder + its tests (1 tiling = grid, shared tiles for neighbours) | 08 §1.4-1.5, 09b §5 | tests pass |
| **Launch E5a** (α sweep, grid and 1/4/8 tilings, 3 seeds) | 09c §8 | 36 runs finished |
| **Launch E3** (bins 6-24 × 10 seeds) overnight | | 50 runs finished |

**Milestone 1 (end of Wed 16):** all code written by you and tested; E0-E5a done or running.

## Phase 2 — Experiment and analyse (Thu 17 - Fri 18 Dec)

| Day | Task |
|---|---|
| Thu 17 | Launch E5b (best α of each, 10 seeds) and E6 (2 × 2: grid/tiles × shaping off/on). Read 06 (planned for Wed 17 in the course schedule) with its §1.6-1.7 |
| Thu 17 | Figures F4-F7; permutation tests with Holm correction |
| Fri 18 | Figures F8-F11 (policy map, value map, visit counts, trajectory); optional E7 (SARSA) |
| Fri 18 | Verdict for each hypothesis in `notes.md`: accepted/rejected, numbers, one sentence of theory |

**Milestone 2 (end of Fri 18):** every figure and table of the report exists and traces to CSVs.

## Phase 3 — Write the report (Sat 19 - Wed 23 Dec)

| Day | Sections (French) | Material |
|---|---|---|
| Sat 19 | Introduction; Description de l'environnement | 09b §1, 00 §6 |
| Sun 20 | État de l'art (paper critique + related work) | 09a §2-3, 09e |
| Mon 21 | Méthodologie; Implémentation | 09b, 09d, 09c part I, `notes.md` gaps table |
| Tue 22 | Expérimentations; Résultats et discussion | 09c part III, your figures, 09f §2 |
| Wed 23 | Conclusion; Références; full reread with the 09f §4 checklist | 09g for perspectives |

**Milestone 3 (end of Wed 23):** complete draft PDF.

## Phase 4 — Margin and oral (Thu 24 - Sun 27 Dec)

- Rerun anything missing or broken; fix the report.
- Oral: answer every question of 09f §3 and the MountainCar questions of 07 out loud, under one minute each, without notes.
- Clean the project `README.md`: one command per figure.
- Final PDF export.
- Only if all of the above is done: Tier 2 of [09i](2-mountaincar-paper/09i-next-level-paper.md) §9 (E9 reference policy, E8 on 2 configs, measured memory and µs/step). Never at the expense of the report.

## Phase 5 — Submit (~Mon 28 Dec)

Code (yours only) + PDF. Check 09f §4 one last time.

## Phase 6 — Exams (29 Dec - 16 Jan)

| When | Work |
|---|---|
| 29-31 Dec | 00-03 review: concepts, worked examples, self-checks |
| 1-3 Jan | 04-06 review (the project already made these strong) |
| 4-6 Jan | 07 question bank closed book, twice; redo weak modules |
| 7-16 Jan | Exams |

## Phase 7 — After the exams (from 17 Jan, no deadline)

| Order | Chapter or extension | Pace |
|---|---|---|
| 1 | 09g extension 1: publish the project write-up on GitHub | 1-2 days |
| 2 | 10 Beyond tables (+ n-step Q-learning on your harness) | 2-3 weeks per module alongside S2 |
| 3 | 11 DQN (compare with your tabular agent) | |
| 4 | 12 Policy gradients | |
| 5 | 13 PPO and SAC (MountainCarContinuous) | |
| 6 | 14 Sim-to-real (144-byte policy on an ESP32; ROS 2) | |
| 7 | 15 Reading and research | ongoing |

## If you fall behind

Keep this order and let the rest slip: (1) Table II with 10 seeds, (2) shaping, (3) tile coding, (4) bins sweep, (5) budget runs, (6) 2 × 2 combination, (7) SARSA. Never cut the report time below 4 days, and never cut the evaluation protocol (seeds, greedy evaluation): that is where the marks are.

## This week, outside the code

- Ask Mme Ben Smida: exact deadline, solo or group, report length.
- Commit the course changes in git (`git add -A course README.md`).
