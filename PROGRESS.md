# Progress

Read this first in every session. Update it at the end.
Labels: FROM PAPER, MEASURED, GUESS.

## Current step

Phase A, step 0 (read repo, course, paper): done on 17 Dec 2026.
Course part 1 reordered on 17 Dec 2026, at the user's request: one new idea per chapter, each word defined before it is used.
Now: read course chapters 01, 02, 03, then 05, 06, 08 and 07.
Next: step 0b, the user writes their own agent with the decay schedule; then step 1, greedy evaluator.

| # | Step | Status |
|---|---|---|
| 0 | Read repo, course and paper | done 17 Dec |
| 0b | Own agent (`agent.py`), written by the user, with the decay schedule | not started |
| 1 | Evaluator (greedy, own env and seeds) | not started |
| 2 | Multi-seed runner | not started |
| 3 | Table II reproduction, 10 seeds | not started |
| 4 | H1: number of bins | not started |
| 5 | H2: alpha and epsilon | not started |
| 6 | H3: gamma | not started |
| 7 | Plots | not started |
| 8 | Report (French) | not started |
| 9 | Oral preparation | not started |

## Decisions

Confirmed:

- Long-term goal of the course: RL for IoT and embedded systems, robotics and cybersecurity. Part 5 (chapter 21 cybersecurity, chapter 22 own projects and work method) was written on 17 Dec 2026, to read after the report. Section 5 of chapter 22 is usable now.
- New course numbers in part 1: the old-to-new table is in `course/README.md`. The previous pages are in `archive/course/2026-12-17-before-reorder/`.
- Hypothesis names: H1 = bins, H2 = alpha/epsilon, H3 = gamma (professor's rule). Course pages now use these names too (fixed 23 Dec; the old budget hypothesis H0 became the optional check E2 of 09c).
- Shaping, tile coding and SARSA come only after H1, H2 and H3.
- Every run writes its config, seed and git hash into its CSV. At most 2-3 processes.

Proposed in course page 09c, to confirm at the step that needs them:

| Item | Proposal | Needed at step |
|---|---|---|
| Evaluation starts | 100 fixed start states, seeds 10,000 to 10,099 | 1 |
| Score | mean greedy return, averaged over the last 5 evaluations of a run | 1 |
| Training seeds | 0 to 9 | 2 |
| Budget | 50,000 episodes per run | 3 |
| Meaning of "decay" | rate(e) = max(floor, min(1, 1 - log10(e / decay))), e = episode from 1, for alpha and epsilon; floors = the paper's alpha and epsilon | 0b |
| Scores for each run | four: final greedy (mean of the last 5 evaluations), best evaluation, training mean of the last 10%, best mean over 100 consecutive training episodes (the last two come from the training CSV) | 1 |
| New runs | Table II: 50. H1 (6, 8, 18, 24 bins; 9 replaced by 8, see ROADMAP-IMPLEMENTATION trap 7): 40. H2 (alpha 0.002, 0.02; epsilon 0, 0.05): 40. H3 (gamma 0.8, 0.9, 1.0): 30. The other values are reused from Table II | 3 to 6 |

## Facts

- MEASURED: baseline CSV (seed 42, 5,000 episodes): last-100 mean -162.4, last-500 mean -185.5, 765 goals, first goal at episode 1,194. Episodes 3,501-4,000 average -199.3, so the agent learned and then regressed. Not converged.
- MEASURED (17 Dec, one process): 1,000 episodes of 200 steps take 12.4 s, about 80 episodes/s, 38 MB of RAM.
- Estimate from that speed: a 50,000-episode run takes at most about 10 min. 50 runs take at most about 9 h on one process, or about 3 h on three.
- FROM PAPER, my reading of the figures: the baseline curve (Fig. 3) stays between about -132 and -165 and ends near -143. Table II gives -108 for the same configuration. Last points of the other curves: gamma 0.55 about -195 (table -200), decay 10 about -135 (table -109), epsilon 0.1 about -166 (table -166), alpha 0.05 about -147 (table -164).
- GUESS: the paper trained for 450,000 to 500,000 episodes. The figures stop at 450,000, and that many episodes would take about 1.6 h at the speed above, close to most training times in Table II (1 h 42 to 3 h 03) but not to the baseline's 8 h 46.

- FOUND (17 Dec): a public MountainCar agent from 1 Nov 2018 (github.com/IsaacPatole/Mountaincar-v0-using-Q-learning) has exactly the paper's knobs: `buckets=(12, 12)`, `min_lr`, `min_epsilon`, `discount`, `decay`. Its formula is the one proposed above. GUESS: the paper used this code or a similar one. No proof that the authors used it.
- Consequence of the formula: alpha and epsilon reach their floor at about episode 980 (decay 100) or 98 (decay 10). After that, the two rows of Table II are the same algorithm.
- CHECKED (23 Dec): the 2018 repo now lives at github.com/init-22/Mountaincar-v0-using-Q-learning (the IsaacPatole link opens it). `get_learning_rate` and `get_epsilon` both compute max(floor, min(1, 1 - log10((t + 1) / decay))), t from 0, called once per episode. Its defaults: decay 25, floors 0.1, discount 1.0, 10,000 episodes. Course page 09k explains the formula.
- PILOT (17 Dec, `archive/course-code/mountaincar_pilot.c`, own C simulator, 10 seeds, 12 x 12 grid, decay formula above). Not for the report: those numbers must come from the user's own CSV files.

| Configuration | Final greedy, 50,000 ep. | Final greedy, 500,000 ep. | Training mean, 500,000 ep. | Paper, end of the curve (my reading) | Paper, Table II |
|---|---|---|---|---|---|
| baseline | -137 (sd 21) | -137 (sd 11) | -140 | -143 | -108 |
| decay 10 | -142 (sd 15) | -141 (sd 10) | -140 | -135 | -109 |
| alpha 0.05 | -147 (sd 11) | -150 (sd 9) | -151 | -147 | -164 |
| epsilon 0.1 | -154 (sd 6) | -151 (sd 5) | -158 | -166 | -166 |
| gamma 0.55 | -167 (sd 11) | -195 (sd 4) | -192 | -195 | -200 |

- Reading of the pilot: 50,000 episodes are enough except for gamma 0.55, which is still falling. The training means are within 8 points of the paper's curves. The best of the 50 evaluations of a baseline run averages -112, so -108 looks like a best value, not a mean (GUESS).
- The pilot already showed the alpha, epsilon and gamma results of Table II. Say in the report that a pilot was used to choose the budget. The number of bins was not piloted.

- MEASURED (17 Dec, `q_learning.py` in gymnasium, baseline with constant alpha and epsilon, 50,000 episodes, seeds 101, 102, 103; CSV files not kept in the repository): training mean of the last 10% = -148.8, -149.0, -117.6 (average -138.5; the pilot gives -134.8 with the same constant settings). Best mean over 100 consecutive episodes = -107.4, -112.0, -105.6 (average -108.3).
- GUESS from these 3 runs: the paper's "Score" of -108 is the best 100-episode mean of a run. To test with the 10 seeds and the 5 configurations of Table II.
- MEASURED: 50,000 episodes take about 8 min 10 s with 3 runs in parallel. 50 runs take about 2 h 20, plus about 10% for the evaluations.

## Open questions

1. `q_learning.py`: course page 09f says it was written by Claude on 9 Dec and is not the version to submit. Default from 17 Dec: the user writes `agent.py`; `q_learning.py` stays as a reference to compare with.
2. "Decay": a formula is proposed above. It stays a GUESS: the paper only says that alpha should decrease through a "decay factor" (section IV.B).
3. For the professor: exact deadline, report length, alone or in a group, meaning of "cumulative reward".
4. The course rule asks for a PDF next to each chapter. The user agreed to install `marked`, `katex` and `mermaid` outside the repository. The install was refused in auto mode and npm is blocked in the sandbox, so the user must run the command. No PDF exists yet.
5. Commit the pending changes before the first real run. Otherwise the git hash in the CSV does not match the code that ran.
