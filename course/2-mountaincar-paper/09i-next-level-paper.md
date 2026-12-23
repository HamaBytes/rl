# 09i — Taking the paper to another level

> **Goal:** turn Chavali et al. (2022) into a stronger paper: same task and method family, but defined, reproducible, measured against an optimum, and with two principled improvements.
> **You need:** 09a, 09c, 09d, 09h. **Time:** 1.5 h to read; the extra experiments are listed with their cost.
> **Rule kept:** no solution code here. Each item says *what* to build and *how to prove it*, and you write it.

---

## 1. Answer first

The original paper has one real result (a 12 × 12 grid Q-learner gets near −110) and many gaps. A much better paper keeps the same simple method and adds **five things the original lacks**:

| # | Contribution | Original paper | Your version | Built on |
|---|---|---|---|---|
| C1 | **Reproducibility audit** | Decay, budget, score, seeds undefined | Every gap filled, justified, and **tested for sensitivity** | 09a §3, notes.md |
| C2 | **Gap to the optimum** | "Close to −110" with no reference | Score compared to a near-optimal policy computed from the known physics | new: E13 |
| C3 | **Measured Table III** | Qualitative "Low / Fast / Poor" | Memory in bytes, time per step, episodes to threshold, with CIs, for Q-learning vs SARSA vs Expected SARSA | 09c E7, new: E10 |
| C4 | **Representation study** | One grid, N = 12 | N sweep, unequal x/v resolution, tile coding | 09c E3, E5, new: E11 |
| C5 | **The paper's energy idea, done right** | "Reward the energy" never defined | Potential-based shaping with mechanical energy, policy invariance proven | 09d, 09c E4 |

Plus a **statistics standard** (10 seeds, 95% CIs, IQM, corrected tests) and a **reproducibility package** that makes every figure regenerate from one command.

C1, C3, C4 and C5 are already in the 09c plan. **C2 is the new idea that raises the level most for the least work.** It answers the question the original never asks: how far from the best possible is "−108"?

## 2. C1 — Reproducibility audit with sensitivity analysis

The original does not say what "decay = 100 / 10" means. Do not just pick one meaning: **test whether the paper's conclusions survive each meaning.** That is a stronger result than any single choice.

**E12 — Decay interpretations** (new experiment; 09c already uses E8 and E9 for H2 and H3)

| Variant | What "decay" means | Source for the meaning |
|---|---|---|
| D0 | nothing decays (constant α and ε) | the simplest reading |
| D1 | α and ε both follow the log schedule of [09k](09k-schedule.md): 1 until episode d, then down to the paper's value as a floor | a public 2018 MountainCar code with the paper's exact knob names (GUESS, 09k §2) |
| D2 | α and ε decay as α₀ · d/(d + k), with d = 100 or 10 | §IV.B says α should decrease with a "decay factor"; a common reading in tutorials |
| D3 | α per visit, α = 1/(1 + n(s,a))^ω | Even-Dar & Mansour (2003); meets Robbins-Monro for 0.5 < ω ≤ 1 |

D1 is the most likely reading, not a proven one. State your main choice as **your** choice in the report.

- **Run:** the paper's 5 Table II configs × D0-D2 (D3 optional) × 10 seeds, at the 50k budget. Reuse E1 for whichever variant you pick as the main one.
- **Hypothesis H-D** (write it before running): "The ranking of Table II's 5 configs is the same under D0, D1 and D2." Rejection: at least one pair of configs swaps order with non-overlapping CIs.
- **Why it matters:** if the ranking changes with the meaning of "decay", the paper's tuning conclusions depend on an unstated choice, and you have proven it.
- **Cost:** about 2 × E1 of compute. If time is short, run D1 and D2 only on the baseline and the decay = 10 config.

## 3. C2 — How far from optimal? (the biggest upgrade)

**Idea.** The original paper is model-free, but MountainCar's physics are public and deterministic:

v′ = clip(v + (a − 1)·0.001 − 0.0025·cos(3x), −0.07, 0.07),  x′ = clip(x + v′, −1.2, 0.6), and v′ is set to 0 when x′ = −1.2 with v′ < 0 (left wall). The episode terminates when x′ ≥ 0.5 **and** v′ ≥ 0 (`goal_velocity = 0` by default). Checked in Gymnasium 1.4.0's `mountain_car.py`, `step()`.

So you can compute a **near-optimal reference policy** by dynamic programming (value iteration, chapter [03b](../1-foundations/03b-dynamic-programming.md)) on a **much finer grid** than 12 × 12, using the known model. This is the "model discretization" idea of Bădică et al. (2022, see [09h](09h-research-update-2026-12-14.md)). It is a reference, not your agent: the agent stays model-free Q-learning.

**E13 — Reference policy**

1. Build a fine grid (start around 150 × 150; try a finer one to check the result stops changing).
2. For each cell centre and each action, apply the physics once and map the result back to a cell: that gives a deterministic transition table.
3. Run value iteration with reward −1 per step, γ = 1 (or 0.999), and value 0 at the goal (x ≥ 0.5).
4. **Validate in the real environment:** run its greedy policy in Gymnasium on your fixed evaluation seeds. Only this measured score counts, because the grid model is an approximation.
5. Check convergence: finer grid → score stops improving within the CI.

**What you report:**

- **Optimality gap** = (your agent's greedy score) − (reference score), with CIs, for every config.
- **Optimal steps per start position:** a curve showing that some starts need more swings than others. This explains why "solved" means an average over 100 episodes: the start position changes the minimum episode length.
- **Hypothesis H-OPT:** "The reference policy scores better than −110 in greedy evaluation, and the paper's 12 × 12 grid stays at least X steps above it." Fix X from your E1 results before you run E13.

**Why it raises the level:** it turns "close to the threshold" into "N steps (k %) from the best possible", a real measurement. It also supports your discretization discussion: the same DP on a 12 × 12 model shows how much is lost to resolution alone, apart from learning.

**Cost:** low. One script, no learning, seconds to minutes per grid. You already study value iteration in chapter 03b, so it also revises that chapter.

**Pitfalls to write about:** a cell of a coarse grid can map to itself under every action (the car moves less than one cell per step), and value iteration then reports the wrong value for it. Use a fine grid, or interpolate between cells. Check termination with the exact rule (x ≥ 0.5 and v ≥ 0), not against cell edges.

## 4. C3 — A Table III with numbers

Replace the paper's qualitative table with measured rows, same seeds and budget for all:

**E10 — Algorithms, measured** (extends E7)

| Metric | How to measure | Unit |
|---|---|---|
| Memory | size of the learned table or weights | bytes (12 × 12 × 3 float64 = 3,456 B; float32 = 1,728 B) |
| Speed | wall-clock per environment step, same machine, single core | µs/step (state CPU, Python, numpy versions) |
| Sample efficiency | episodes until greedy eval ≥ −130 and ≥ −110 (if reached) | episodes, median and IQR over seeds |
| Final quality | greedy eval score at the end | mean ± 95% CI |
| Stability | standard deviation across seeds of the final score | steps |

Algorithms: Q-learning, SARSA, Expected SARSA (one-line target change each, chapter [06](../1-foundations/06-sarsa-q-learning.md)). Run them at ε = 0.01 and ε = 0.1: the paper's claim only becomes testable when exploration is large enough for the targets to differ.

Never report "training time" in hours like the paper does. Hours depend on the machine and on Jupyter overhead. Report episodes and environment steps, then µs/step once.

## 5. C4 — Representation study, one step further

In addition to E3 (N sweep) and E5 (tile coding):

**E11 — Unequal resolution** (new, optional). Position and velocity matter differently. One web project used a 17 × 14 grid ([09h](09h-research-update-2026-12-14.md) §4). Test at least a few (Nx, Nv) pairs with about the same total number of cells (e.g. 8 × 18, 12 × 12, 18 × 8).

- **Hypothesis H-XV:** "At equal cell count, more velocity bins help more than more position bins." Theory: the swing-up depends on the sign and size of v near v = 0 (look at your F10 visit-count map).
- **Cost:** 3-5 configs × 10 seeds, like E3.

Report Strobel (2022)'s finding next to yours: tile coding best on reward, grid most stable ([09h](09h-research-update-2026-12-14.md) §1). Do your seeds confirm both halves?

## 6. Statistics standard (applies to every experiment)

| Rule | Why | Source |
|---|---|---|
| 10 training seeds per config, fixed evaluation seeds disjoint from training | single runs mislead in RL | Henderson et al. 2018 |
| Report mean **and** interquartile mean (IQM) with 95% stratified bootstrap CIs | IQM is robust to one bad seed | Agarwal et al. 2021 |
| Show score distributions (performance profiles or box plots), not only means | shows spread and failures | Agarwal et al. 2021 |
| Two-config comparisons: permutation test; several at once: Holm correction | avoids "significant by chance" | 07 §5 |
| State the number of evaluation episodes and that return = −steps | one metric, not two | 07 §7 |
| Pre-register hypotheses in `notes.md` with dates before running | stops you fitting the story to the data | 09c §8 |

All of this is doable in numpy, without new libraries (07 §4-5).

## 7. Reproducibility package

What a reviewer should be able to do in 3 commands: install, run, regenerate the figures.

| Item | Done when |
|---|---|
| `uv.lock` pinned (already there), Python version recorded | `uv sync` reproduces the environment |
| One config file per experiment (E0-E13), seeds inside | no hard-coded values in scripts |
| One CSV per run, named from its config | a figure can be traced to its CSVs |
| One script that regenerates every figure and table from the CSVs | nothing is hand-edited |
| Reproducibility test: same seed → identical CSV, byte for byte | already true for your current code (notes.md) |
| `README` with the exact commands, hardware, time per experiment | a stranger can rerun it |
| `CITATION.cff` and a licence | the repo can be cited |

The report then states: "All code, configurations, seeds and raw results are available at [repository]."

## 8. The upgraded paper: structure (IEEE conference, about 6 pages)

**Possible title:** *Tabular Q-Learning on Mountain Car Revisited: A Reproducible Study of Discretization, Exploration Schedules and Energy-Based Reward Shaping*

| Section | Content | Feeds from |
|---|---|---|
| Abstract | Problem, the 5 contributions, 3 headline numbers with CIs | your results |
| I. Introduction | Why MountainCar is hard (sparse reward, momentum); what the original left open; contributions C1-C5 as a list | 09b §1, 09a §3 |
| II. Related work | Origin (Moore 1990), textbook (Sutton & Barto), closest work (Bădică et al. 2022), representation comparison (Strobel 2022), discretization theory, shaping (Ng 1999), evaluation (Henderson 2018, Agarwal 2021) | 09e, 09h |
| III. Background | MDP, Q-learning update **with α and the TD error** (the original's Eq. (1) lacks both), terminated vs truncated | 09b §1-3, 04 |
| IV. Method | Grid and tile coding (equations, index formula), schedules D0-D3, energy potential Φ(x, v) = ½v² + (0.0025/3)·sin(3x) and the invariance theorem | 08, 09b §4-7, 09d |
| V. Protocol | Seeds, budget, greedy evaluation, metrics, statistics, reference policy (E13) | 09c §4-8, this page §3, §6 |
| VI. Results | (a) Table II reproduced vs the paper; (b) decay sensitivity; (c) optimality gap; (d) measured Table III; (e) representation; (f) shaping | E0-E13 |
| VII. Discussion | What the original got right (γ = 0.55 fails, simplicity); what was unsupported; limitations (one environment, one physics) | 09f §2 |
| VIII. Conclusion and future work | Correct future work: DQN for discrete actions, PPO/SAC on MountainCarContinuous (not "TD3 on v0"), embedded deployment | 09g, 13 |

**The key figure** (one image that sums up the paper): greedy score vs episodes for grid, tiles, and grid + shaping, mean and CI bands, with a horizontal line for the reference policy (E13) and one for −110.

## 9. Priorities against the 28 Dec deadline

| Tier | What | When |
|---|---|---|
| 1 — needed for the grade | E0, E1, E3, E8, E9 of 09c (baselines, Table II, H1, H2, H3), the statistics standard (§6), the report (09f) | before the report deadline, as in the roadmap |
| 2 — cheap, high value | E13 reference policy (a few hours), E12 on 2 configs, E4 shaping, measured memory and µs/step | only if Tier 1 is done |
| 3 — after the grade | E2, E5-E7 in full, E10, E11, the full reproducibility package, rewriting as a 6-page paper | January |

**Do not** let Tier 2 eat the report time. A rigorous Tier 1 already beats the original paper.

## 10. Where to send it (after the grade, check every date and rule)

| Option | Fit | Status |
|---|---|---|
| Your school's or a national student research day / poster session | lowest barrier, good first step | ask your supervisor |
| A regional IEEE conference like the original (IEEE regional sections hold several each year) | same level as the original paper, so a corrected reproduction is a fair submission | look at IEEE's conference search for 2027 calls |
| ML Reproducibility Challenge (MLRC) | built for reproductions; usually targets recent ML papers from major venues, so a 2022 regional paper may not qualify | check the current edition's scope before spending time |
| A preprint on arXiv (cs.LG) | free, citable; needs an endorser for a first submission | ask a supervisor who has published there |

Talk to Mme Ben Smida before submitting anything: a course project published outside may have rules about co-authorship.

## 11. Self-check

1. In one sentence each, what do C1 and C2 add that the original paper does not have?
2. Why must the E13 reference policy be evaluated in the real environment and not only on the grid model?
3. Why are hours of training time a bad metric for comparing algorithms, and what replaces them?
4. What result of E12 would show that the paper's tuning conclusions are fragile?
5. Write the correct Q-learning update that Eq. (1) of the original should have been.

## Answers

1. C1: shows which of the paper's conclusions depend on choices it never stated. C2: places the score relative to the best achievable, instead of relative to an arbitrary threshold.
2. The grid model only approximates the dynamics (cells can map to themselves, edges are rounded); the true score of a policy exists only in the real environment.
3. They depend on hardware, software and overhead. Report episodes and environment steps to a threshold, plus time per step measured once on stated hardware.
4. Two configs swapping rank between decay interpretations, with non-overlapping CIs.
5. Q(s,a) ← Q(s,a) + α[r + γ·max_a′ Q(s′,a′) − Q(s,a)], with the target r alone when the episode terminates at the goal.

## References

- Chavali S.T. et al. (2022). IEEE MysuruCon. https://doi.org/10.1109/mysurucon55714.2022.9972352
- Bădică A. et al. (2022). ACIIDS. https://doi.org/10.1007/978-3-031-21743-2_12
- Strobel S. (2022). HAW Hamburg. https://autosys.informatik.haw-hamburg.de/papers/2022StrobelSebastian.pdf
- Even-Dar E., Mansour Y. (2003). Learning Rates for Q-learning. JMLR 5. https://jmlr.org/papers/v5/evendar03a.html
- Ng A.Y., Harada D., Russell S. (1999). Policy invariance under reward transformations. ICML.
- Henderson P. et al. (2018). Deep RL that Matters. AAAI.
- Agarwal R. et al. (2021). Deep RL at the Edge of the Statistical Precipice. NeurIPS. https://arxiv.org/abs/2108.13264
- Gymnasium MountainCar source (dynamics used in §3): https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/mountain_car.py (check the exact lines before you quote them)

**Next:** [09f — Report and defence](09f-report-and-defence.md) · [Part 2 hub](README.md)
