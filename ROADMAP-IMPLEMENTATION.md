# Implementation roadmap, 18 to 28 December 2026

**Labels.** KNOWN = read in a file of this repo; "run today" = measured by running the code on 18 Dec. OPINION = advice. GUESS = not verified. A label at the top of a section covers all of it, except where another label appears.
`mountaincar-paper-guide.md` is not in the repo (KNOWN), so its Parts 3, 5, 6 and 8 are not used. This file replaces the dates of `course/ROADMAP.md` (OPINION).

## A. State of the code (KNOWN)

**Read this first.** `09f` line 66 and `PROGRESS.md` line 78 say that Claude wrote `q_learning.py` on 9 Dec and that it is not the version to submit. So the plan starts with your own `agent.py`. Use `q_learning.py` only to compare results.

| Works in `q_learning.py` | Missing |
|---|---|
| grid: floor, then clip; 3 hand checks (l. 26-35) | your own agent and a test file |
| ε-greedy with random tie-break (l. 39-51) | decay of α: the "decay 10" row of Table II cannot run |
| no future on `terminated`, bootstrap on `truncated` (l. 82-88) | greedy evaluation (ε = 0, no update); Q is thrown away (l. 124) |
| same seed gives the same 5,000-episode CSV, byte for byte (run today) | runner for 10 seeds; settings and git hash in each CSV |
| the CSV agrees with `notes.md`: 765 goals, last-100 mean −162.4 (run today) | H1, H2, H3 in `notes.md`; statistics, figures, report |

## B. Lessons (section contents KNOWN; levels OPINION)

| Lesson file (in `course/`) | Level | Concepts to master | Unlocks | Report section |
|---|---|---|---|---|
| `08-discretization-tile-coding.md` §1-3, 6 | master | index formula, clip, coarse or fine, aliasing (one cell mixes different states) | `discretize`, H1 | Méthodologie, Résultats |
| `01-bandits.md` §3-5 | master | constant step, ε-greedy, ties, optimistic start | `epsilon_greedy` | Méthodologie |
| `05-td-prediction.md` §2-4, 7 | master | target, TD error, bootstrapping, terminated or truncated | `q_update` | Méthodologie |
| `06-sarsa-q-learning.md` §2-8 | master | max in the target, off-policy, range of Q, roles of α, γ, ε | `train`, H2 | Méthodologie, Résultats |
| `02-states-markov-mdp.md` §2, 5-7 | master | Markov, return, horizon 1/(1−γ) | H3 | Environnement, Résultats |
| `07-evaluation.md` §1-7 | master | test or training noise, seeds, interval, permutation test, Holm | `evaluate`, statistics | Expérimentations |
| `09c-architecture-roadmap-evaluation.md` §3-6, 8 | master | fixed protocol, metrics, decision rule | runner, hypotheses | Expérimentations |
| `09j-reading-curves-convergence.md` §1-7 | master | curves A, B, C; convergence rule; 4 sentences per figure | figures | Résultats |
| `09a-paper-analysis-and-strategy.md` §3-4, 7 | master | the 12 problems of the paper; fact, consequence, answer | Table II | État de l'art |
| `09f-report-and-defence.md` | master | content of the 9 sections, checklist | report | all |
| `00-gymnasium.md` §2, 7 | know | five return values, seeding traps | `train` | Environnement |
| `03-values-bellman.md` §1, 4, 5 | know | value, optimal equation, argmax | `q_update` | Méthodologie |
| `06b-convergence-and-choice.md` §3 | know | three convergence conditions | decay choice | Conclusion |
| `09-mountaincar-project.md` §2-5 | know | five configurations, form of a hypothesis | H1-H3 | Expérimentations |
| `09b-theory-for-the-project.md` §1-3, 6, 8 | know | each formula with numbers | `schedule` | Méthodologie |
| `09e-related-implementations.md`, `09h-research-update-2026-12-14.md` | know | closest works, and what was really read | report | État de l'art |
| `0b-physics-mechanics.md` §4-5 | know | engine weaker than gravity, energy | report | Environnement |
| `0a-maths-for-rl.md`, `07b-review.md`, `09g-future-path.md` | know | symbols when blocked; self-test; next steps | oral | Conclusion |
| all other files | later | section E | | |

**Professor's metrics (OPINION).** Cumulative reward: show the return per episode and the sum since episode 1. Number of episodes: the budget, plus episodes to reach −130 and −110. Convergence: the rule of `09j` §4, fixed before the runs. Learning curves: mean of 10 seeds with a band.

## C. Day by day (OPINION; reference numbers KNOWN)

| Day | Lessons (min) | Build step | Done when |
|---|---|---|---|
| **Fri 18** | 08 (30), 01 (20), 05 (30), 06 §2-6 (45) | `test_agent.py` first (plain `assert`; pytest is not installed), then `agent.py`: `discretize(obs, n_bins) -> (i, j)`, `epsilon_greedy(Q, s, eps, rng) -> a`, `q_update(Q, s, a, r, s2, terminated, alpha, gamma)`. Ask the professor for the exact deadline | tests pass: corners (0,0) and (11,11); (−0.5, 0.02) → (4,7); zeros → each action about 1/3 of 10,000 draws; Q −20, r −1, max −15, α 0.1, γ 0.99 → −19.585; Q −10, r −1, terminated, α 0.5 → −5.5 |
| **Sat 19** (meeting 10:00, about 3 h left) | 06 §7-8 (15), 00 (10), 06b (15), 09b (25), 09k (20) | `schedule(ep, decay, floor) -> rate`, rate = max(floor, min(1, 1 − log10(ep/decay))), for α and ε. `train(cfg, seed) -> (Q, visits, rows)`. Write your choices in `notes.md`: decay, score, budget, seeds | `schedule(300, 100, 0.008)` = 0.523 and `schedule(982, 100, 0.008)` = 0.008; two runs with one seed: `cmp` prints nothing; 5,000 episodes end clearly above −200 |
| **Sun 20** | 07 §1-4 (45), 09c (30), 09 (15) | `evaluate(policy, start_seeds) -> (mean_return, success_rate)` with its own env and rng. `run_all(configs, seeds, workers)`: skips finished runs; saves Q and visits. **Write H1-H3 with date and rejection rule, commit** | random → −200, 0%; "push with the motion" → −119.5, 100% on seeds 10,000-10,099; training CSV identical with evaluation on or off; smoke test S1. **Night: E1** |
| **Mon 21** | 09j §1-4 (35), 09a §3 (15) | `moving_average(x, w)`, `converged(evals) -> bool`, one script from CSV to figures; Table II beside the paper | 50 training and 50 evaluation CSVs; window 3 on −200, −200, −170, −160 → −190, −176.7; last point of curve B = sum of the rewards; 3 figures saved; S2. **Night: H1, H2, H3** |
| **Tue 22** | 07 §5-6 (30), 09c §6 (10) | `bootstrap_ci(scores) -> (low, high)`, `permutation_p(a, b) -> p`, `holm(pvals) -> list`. Then H1: compare each N with 12 only (4 tests) | example of 07 §5: interval of A about [−133, −128], p about 0.02; Holm on 0.01, 0.03, 0.04 keeps the first only; H1 figure and verdict in `notes.md`. Spare night for reruns |
| **Wed 23** | 02 §5-6 (15), 09j §5-6 (15) | H2 (α and ε tested separately), H3, maps of actions and visits | 3 verdicts: number, interval, p, one sentence of theory; one command rebuilds all figures; results committed and **frozen** |
| **Thu 24** | 09f (20), 09j §7 (10), 0b (15) | Report in French: Environnement, Méthodologie, Implémentation | 3 sections drafted; every hyperparameter has a reason; discretization has its formula and one worked example |
| **Fri 25** | 09b §6, 8 (10) | Expérimentations, Résultats et discussion | every number names its CSV; each hypothesis accepted or rejected, with its limit |
| **Sat 26** | 09a (25), 09e + 09h (35), 09g (10) | État de l'art, Introduction, Conclusion, Références | complete PDF, 9 sections; you opened every reference |
| **Sun 27** | 09f §3-4 (20), 07b §4 (30) | reread, oral practice, test on a fresh clone | `uv sync` + one command rebuilds the figures; checklist 09f §4 ticked |
| **Mon 28** | none | margin, submit | confirmation received |

- **If 02 and 03 (planned for Thu 17) are not done:** read 02 §2, 5, 6 and 03 §1, 4 today (40 min), and move `q_update` to Saturday.
- **Shaping and tile coding** have no slot. H1-H3 are written up on 25 Dec at the earliest, too late for a fair test. Put them in "Perspectives".
- **If you are late,** cut the maps first, then sweep values. Never cut the seeds, the greedy evaluation or the report days.

## D. Long runs (choices OPINION; run times GUESS, computed from the measured speed)

**Speed (KNOWN, run today).** 7 processes gave 318 episodes/s in total, on 200-step episodes (the slowest case), while the laptop already had a load of 13 on 16 threads. One process uses 39 MB. With 10% for evaluation, 50,000 episodes take about **20 min**, 7 runs at a time. An idle laptop is probably faster (GUESS). Use **7 workers**: 8 physical cores minus 1.

| Run | Launch | Content (50,000 episodes, seeds 0-9) | Estimate | Must pass first |
|---|---|---|---|---|
| Pre-flight | Sun 20, 19:00 | baseline, seed 0 only | 20 min | all tests |
| **E1** | Sun 20, 22:00 | 5 configurations of Table II = 50 runs | 2 h 40 | **S1:** 5 configurations × 2 seeds × 1,000 episodes (about 1 min): 20 CSVs with the right settings; a second launch skips everything |
| **H1** | Mon 21, 22:00 | 6, 8, 18, 24 bins = 40 runs | 2 h | **S2:** the 11 new configurations × 1 seed × 1,000 episodes: Q has shape (N, N, 3); the ε column ends at its real floor, 0 included; min Q ≥ −1/(1−γ) when γ < 1 |
| **H2** | chained after H1 | α 0.002, 0.02; ε 0, 0.05 = 40 runs | 2 h | S2 |
| **H3** | chained after H2 | γ 0.8, 0.9, 1.0 = 30 runs | 1 h 40 | S2 |

The other values come from E1. Before each launch: commit, plug in, disable sleep, and look at `top`, because something was using the CPU today (OPINION).

## E. Skip until after 28 December (OPINION)

`0c-maths-for-neural-networks.md` · `03b-dynamic-programming.md` · `04-monte-carlo.md` · `07c-frozenlake-lab.md` · `08` §4-5 (tile coding) · `09d-reward-shaping.md` · `09i-next-level-paper.md` · all of `3-beyond-tables/` (10 to 15), `4-embedded-iot-robotics/` (16 to 20) and `5-security-and-projects/` (21, 22).

## F. Mistakes found (KNOWN unless marked; none was fixed)

**Code, `q_learning.py`**
1. **`--eps 0` does not give ε = 0.** Line 99 applies the floor `--eps-min` (default 0.01) from episode 2. Run today: the ε column reads 0.0, 0.01, 0.01. H2 needs ε = 0, so avoid this in your version.
2. **Different runs can share one file name** (l. 126): episodes, ε floor and decay are missing from it. `notes.md` lists baseline runs of 500 and 5,000 episodes, but only one file exists. The α = 0.1 run has no CSV either. Numbers without a CSV cannot go in the report.
3. **One seed feeds two generators** (l. 57, 69). Run today: the environment and the agent draw the same random numbers, so start positions and exploration are not independent. The effect is probably small (GUESS). Hint: `np.random.SeedSequence.spawn`.
4. The header says that the default run has 500 episodes (l. 3); the default is 5,000 (l. 119).

**Notes and course**

*Course audit, 23 Dec: points 5, 7, 8, 9, 10, 11 and 12 are now fixed in the course pages (07, 09, 09b, 09c, 09j). The bugs of points 1 to 4 are in your code: you fix them.*

5. −200 does not always mean failure: 6 episodes of your CSV reach the flag exactly at step 200 (run today). Count successes with `terminated`.
6. `notes.md` l. 46 reads Fig. 3-7 as −135 to −185; `PROGRESS.md` l. 54 reads about −195 for γ = 0.55. Check the PDF before you quote.
7. **9 bins is a trap for H1.** It is the only odd value of the sweep. With odd N, the middle velocity cell mixes cars moving left and right (run today: v = ±0.003 share a cell for N = 9, not for 6, 12, 18, 24). A bad score could come from this, not from resolution. Section D uses 8 instead (OPINION).
8. `09c` l. 77 puts shaping and tiles before bins, against your brief. `09`, `09c` and `09j` also use other names (H0 = budget, H1 = bins, H2 = γ).
9. `09` l. 65 says that γ = 0.55 never reaches the flag. The pilot in `PROGRESS.md` gives −167 at 50,000 episodes, so it does. Write H3 as a gap in points.
10. `09c` l. 137 predicts that α = 0.05 leads at 50,000 episodes. With decay, the pilot shows the opposite (−147 against −137). Write a new H2, and say in the report that you had seen a pilot.
11. The test "all Q in [−100, 0]" (`09c` l. 58) holds only for γ = 0.99. With γ = 1.0 there is no lower bound: Q reached −125 after 1,500 episodes (run today).
12. The −119.5 rule hides a detail: push right when v = 0. Otherwise it scores −134.4 (run today).
13. `course/ROADMAP.md` l. 39 allows 2-3 processes because 12 filled the RAM. At 39 MB each, 12 need about 0.5 GB, so the cause was probably something else (GUESS).

**Expect this (GUESS).** In the pilot, baseline seeds spread by 21 points (standard deviation). With 10 seeds, gaps under about 15 points may not pass the test. "No evidence of a difference" is then a valid verdict.

No question blocks this plan.
