# 09h — Research update (14 Dec 2026): new papers, forums, GitHub

> **Goal:** add what a fresh search found to the state of the art of [09a](09a-paper-analysis-and-strategy.md) §3 and [09e](09e-related-implementations.md), and turn forum bug reports into tests for your code.
> **You need:** 09a, 09e. **Time:** 45 min.
> **How this was checked:** web search on 14 Dec 2026. For most items only the abstract, a search snippet or the first pages were read, and the table says which. Open the source before you quote a number in the report.

---

## 1. Answer first

1. **Few papers cite Chavali et al. (2022), and none found so far reproduces it.** Checked on 17 Dec 2026: Crossref counts 3 citations, Semantic Scholar 5. In the citation contexts that could be read, the paper is only mentioned in passing. This corrects the version of 14 Dec, which said that nobody cites it. The gap stays open for your upgraded version ([09i](09i-next-level-paper.md)).
2. **A closer peer paper exists from the same year:** Bădică, Bădică, Ivanović and Logofătu, *Experiments with Solving Mountain Car Problem Using State Discretization and Q-Learning*, ACIIDS 2022 (Springer LNCS/LNAI), DOI 10.1007/978-3-031-21743-2_12. It combines **model** discretization with Q-learning to derive a control policy. This is the paper to compare against in your *État de l'art*, much more than the paper's own references.
3. **A thesis compares three representations on MountainCar-v0:** Strobel (2022), HAW Hamburg, in German, read in full on 17 Dec. 10 runs per method. Grid of 19 × 15 cells, α = 0.1, 10,000 episodes: mean test reward −145.9. Tile coding, 7 tilings of 14 × 14: above −110 after about 1,000 episodes. DQN: −134.3. **The grid is the most stable of the three.** This supports H-B and gives an honest counterpoint. One error in the thesis: it says that the reward at the goal is 0; in Gymnasium 1.4.0 it is −1.
4. **Forums show the same 5 bugs again and again.** Each one becomes a test or a check in your code (section 3).

## 2. New literature (add to 09a §3 and 09e §3)

| Work | What it does | Relevance to your paper | How much was read |
|---|---|---|---|
| Bădică A., Bădică C., Ivanović M., Logofătu D. (2022). *Experiments with Solving Mountain Car Problem Using State Discretization and Q-Learning*. ACIIDS 2022, Springer. DOI 10.1007/978-3-031-21743-2_12 | Simulates the Mountain Car model numerically, then derives a control policy with model discretization + Q-learning | Same problem, same method family, same year, peer-reviewed. Cite it as the closest related work | Abstract and citation block only; full text is paywalled |
| Strobel S. (2022). *Vergleich verschiedener Verfahren zur Lösung des MountainCar-v0 Problems*. HAW Hamburg. autosys.informatik.haw-hamburg.de/papers/2022StrobelSebastian.pdf | Discretization vs tile coding vs DQN on MountainCar-v0, hyperparameters tuned by several tests | Ranking (tiles > DQN > grid on reward; grid most stable) is a prediction you can test with seeds | Read in full (17 Dec); German |
| arXiv 2307.04841, *Loss Dynamics of Temporal Difference Reinforcement Learning* | Uses a policy trained by tabular ε-greedy Q-learning on MountainCar-v0 with ε = 0.1, γ = 0.99, step size 0.01 | An independent set of tabular settings near the paper's α | Search snippet only |
| arXiv 2401.15196, *Regularized Q-Learning with Linear Function Approximation* | Reports MountainCar returns, noting the return lies in [−200, 0] because of the 200-step cap | Confirms the metric bounds you state in 09b §9 | Search snippet only |
| Belamfedel Alaoui & Saoud (2024), arXiv 2406.01548 | Discretization with symbolic abstractions and bounds on Q | Already in 09a; appeared again: the main recent theory on how to discretize | Already listed in 09a |
| Wikipedia, *Mountain car problem* | History and standard formulation (Moore 1990) | A pointer to the origin, never a source to cite | Overview |

**What changes in your related-work section:** replace the paper's off-topic references (Viterbi, eye gaze) with this order: origin (Moore 1990), the textbook (Sutton & Barto, Ex. 10.1), the closest peer work (Bădică et al. 2022), the representation comparison (Strobel 2022), then theory on discretization (Sinclair et al. 2019; Belamfedel Alaoui & Saoud 2024).

## 3. Forums: frequent bugs, and the check each one needs

Source: an r/reinforcementlearning thread (Apr 2024, "Reward function for MountainCar in gym using Q-learning", where the agent never reached the flag), plus tutorials found alongside it. These are forum claims, not evidence. Use them as a list of things to test.

| # | Bug seen on the forum | Check in your code (write it as a test or an assert) | Course page |
|---|---|---|---|
| 1 | ε "decayed" with a function whose result was never assigned, so ε stayed constant | Log ε every episode (your CSV already has an `epsilon` column) and assert it changes when decay < 1 | 06 §8, 09c §3 |
| 2 | Target used the wrong next-state value instead of max over actions of Q(s′, ·) | Hand-check one update on a 2-state toy table | 06 §5 |
| 3 | γ too low (0.95 called "very low"): a solved run needs about 100 steps, so the flag's value fades | Your H3 (γ) has γ = 0.55 as its extreme case; compute γ^100 for 0.95 and 0.99 in the report | 02 §6, 09b §2 |
| 4 | Q initialised far above the real return scale, so the agent kept exploring forever | You use zero init on purpose (optimistic but bounded): explain it, and run the pessimistic ablation (start at −100) of 09b §6 | 06 §6, 09b §6 |
| 5 | Too few episodes: about 20,000 episodes to reach the flag "pretty consistently", still not "solved" | Matches your 5k / 20k runs and the budget check (09c, E2) | 09, 09c E2 |

Forum data point worth quoting carefully: a commenter says a solved agent scores between about −80 and −100 per episode. Treat it as an order of magnitude for the best achievable score, not as a measured optimum.

## 4. GitHub and course pages: new data points (self-reported)

| Source | Design | Reported (by its authors) | Lesson |
|---|---|---|---|
| malzantot gist (MountainCar-v0, Q-learning) | 40 × 40 grid, 10,000 iterations | average about −130 in one run | 40 × 40 is the folk default; one run only |
| ffcmarcellino.github.io, Mountain Car project | 17 × 14 = 238 states, γ = 1, sweep α ∈ {0.5, 0.1, 0.01} and ε ∈ {0.5, 0.01}, best 2 retrained for 2,000 episodes | figure only (numbers not read) | A non-square grid: resolution per dimension can differ, which supports an x/v resolution experiment |
| A tabular MountainCar CLI project (gitlink mirror) | 20 bins default, separate train and evaluate commands | not read | The train/evaluate split matches your 09c architecture |
| FarzamTP/Q-Learning-Mountain-Car | Q-table phase then deep Q phase; Q-table snapshots at 1k and 60k episodes | not read | Value-map snapshots over time are a good figure (your F9 at several checkpoints) |
| UMBC CMSC 478 (Spring 2024), Homework 4 | coursework on coarse vs fine discretization | n/a | Your H1 (bins sweet spot) is a standard teaching experiment: do it with seeds to stand out |
| CMU 10-601 recitation 9 | Q-learning on Mountain Car in coursework | n/a | Same |

Same rule as 09e: compare design choices with these, never put their numbers next to yours as if they were the same measurement.

## 5. Facts re-checked for the report

| Fact | Status on 14 Dec 2026 |
|---|---|
| Observation space `Box([-1.2, -0.07], [0.6, 0.07], (2,), float32)` | Matches the current Gymnasium page |
| Goal: position ≥ 0.5; episode length 200 | Stated in the legacy Gym docs; the current page keeps v0 as the only version |
| `reward_threshold = -110`, `max_episode_steps = 200` | Checked in code on 14 Dec 2026: `gym.spec("MountainCar-v0")` gives −110.0 and 200 with Gymnasium 1.4.0 (this repo's `uv.lock`). Cite the registration file (09a §8) |
| Termination rule | x ≥ 0.5 **and** v ≥ `goal_velocity` (0 by default), from `mountain_car.py` `step()`. Most write-ups, the paper included, mention only x ≥ 0.5 |
| Version history | Only "v0: initial version"; the dynamics have not changed since Gym, so the paper's Gym results and your Gymnasium 1.4.0 runs use the same task |

## 6. Exercises

1. Open Google Scholar's "Cited by" for the paper and look for a reproduction. If you find none, write: "To our knowledge, no reproduction of [Chavali et al.] has been published", with the date of your search.
2. Add the 5 forum checks of section 3 to your test list in `notes.md`, each with the test name you will give it.
3. Compare the tile-coding settings of Strobel (7 tilings of 14 × 14, α = 0.1 / 7) with yours in E5.

## References

- Bădică A. et al. (2022). ACIIDS 2022, Springer. https://doi.org/10.1007/978-3-031-21743-2_12 (also listed by Unpaywall: https://unpaywall.org/10.1007%2F978-3-031-21743-2_12)
- Strobel S. (2022). HAW Hamburg. https://autosys.informatik.haw-hamburg.de/papers/2022StrobelSebastian.pdf
- *Loss Dynamics of Temporal Difference Reinforcement Learning*. https://arxiv.org/pdf/2307.04841
- *Regularized Q-Learning with Linear Function Approximation*. https://arxiv.org/pdf/2401.15196
- Belamfedel Alaoui S., Saoud A. (2024). https://arxiv.org/pdf/2406.01548
- r/reinforcementlearning thread, Apr 2024 (via a Redlib mirror): https://redlib.ssps.io/r/reinforcementlearning/comments/1bzm0qp/reward_function_for_mountaincar_in_gym_using
- malzantot gist: https://gist.github.com/malzantot/9d1d3fa4fdc4a101bc48a135d8f9a289
- ffcmarcellino Mountain Car project: https://ffcmarcellino.github.io/projects/mountain_car.html
- Tabular CLI project (mirror): https://www.gitlink.org.cn/mirrors/MountainCar
- FarzamTP/Q-Learning-Mountain-Car: https://github.com/FarzamTP/Q-Learning-Mountain-Car
- UMBC CMSC 478 Homework 4: https://www.csee.umbc.edu/courses/undergraduate/478/spring2024/Homework%204%20Assignment.ipynb
- CMU 10-601 recitation 9: https://cs.cmu.edu/~10601/recitation/recitation9.pdf
- Gymnasium Mountain Car page: https://gymnasium.farama.org/environments/classic_control/mountain_car/
- Wikipedia, Mountain car problem: https://en.wikipedia.org/wiki/Mountain_car_problem

**Next:** [09i — Taking the paper to another level](09i-next-level-paper.md) · [Part 2 hub](README.md)
