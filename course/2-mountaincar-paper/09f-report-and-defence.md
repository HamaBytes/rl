# 09f — Report and defence: what goes where

> **Goal:** turn the experiments into the 9 required report sections (in French) and prepare the oral.
> **You need:** 09a-09e and your results. **Time:** the report itself takes several days (24 to 26 Dec in the [roadmap](../ROADMAP.md)).

## 1. The 9 required sections, fed by this course

The assignment requires these sections in this order. The right-hand column says where the material already is.

| Section (French title) | What it must contain | Source in this course |
|---|---|---|
| **Introduction** | problem, context, motivation, objectives | 09b §1 (why MountainCar is hard); your objective: a rigorous reproduction + 2 measured improvements |
| **État de l'art** | analysis of the paper + related work | 09a §3 (12 documented problems, cite page/section), 09e §1-3 |
| **Description de l'environnement** | variables, ranges, actions, reward, termination | 09b §1, Gymnasium docs; correct the paper's start position |
| **Méthodologie** | approach and justification | 09b §3-8, 09d §1, 09k §9 (a French paragraph on the α and ε schedule); every paper gap and your choice (notes.md table) |
| **Implémentation** | tools, libraries, architecture, technical choices | 09c part I (shared agent, swappable representation and shaping), versions from `uv.lock` |
| **Expérimentations** | protocol, hyperparameters, evaluation strategy | 09c §4-8: budget, seeds, evaluation seeds, metrics, hypotheses written before running |
| **Résultats et discussion** | results, interpretation, comparison, critical discussion | your CSVs → figures (09c §9), read with 09j; for each hypothesis: accepted/rejected, why, link to theory |
| **Conclusion** | main results, limits, perspectives | limits: 09 §3 (convergence conditions), aliasing, one environment; perspectives: 09g |
| **Références** | papers, datasets, documentation | 09a §8, 09e §3-4; only sources you actually opened |

Rule from the assignment: numbers and screenshots alone are not enough. Every figure needs one paragraph that says **what you see, why (theory), and what it implies**.

## 2. Discussion points that make the report strong

1. **Reproducibility of the paper.** You could not reproduce Table II exactly because "decay", the episode count, the score definition and seeds are missing. Show your numbers next to theirs with your definition stated.
2. **Budget effect (optional check E2 of 09c).** If α = 0.05 beats 0.008 at 50k but not at 200k, the paper's ranking depends on an unreported budget.
3. **Why ε barely matters (optimistic initialization).** 06 §6 and 09b §6.
4. **Why γ = 0.55 fails.** Effective horizon ≈ 2 steps; Q ≈ −2.22 everywhere far from the goal (02 §6).
5. **Aliasing and the bins sweet spot (H1).** Compare with what coursework repos report (09e §2), as context only.
6. **Shaping (H-A).** Faster learning without changing the optimum, measured on the original reward; the sub-cell information point (09d §1.5).
7. **Tile coding (H-B).** Generalization vs memory; with 1 tiling it reduces to the grid, so the comparison isolates one change.
8. **Paper's Table III claims.** No numbers; your optional SARSA run is the only evidence either way.
9. **Honest limits.** One environment, tabular scale, no convergence guarantee, finite seeds.

## 3. Oral defence: questions to expect

Practise answering each in under one minute, without notes.

| Question | Where the answer is |
|---|---|
| Write the Q-learning update and explain each term | 06 §5, 09b §3 |
| Why bootstrap on truncated but not on terminated? | 05 §4, Pardo et al. 2018 |
| Why are all correct Q-values in [−100, 0]? | 06 §6 |
| How does your discretization work? Edge case? | 08 §2, 09b §4 |
| Is your agent guaranteed to converge? | 06b §3, 09 §3, 09b §8 |
| Why did you choose 12 bins? Is it optimal? | H1 results |
| What exactly is "decay" in your code? Why? | your notes.md choice, 09k, 06b §3, 09b §8 |
| Why potential-based shaping and not a simple bonus? | 09d §1.2-1.3 |
| Derive your potential | 09d §1.4 |
| Is tile coding still tabular Q-learning? | 08 §4, 09b §5 |
| How many seeds, and why is one seed not enough? | 07 §2 and §4, 09c §4-6 |
| Why does your score differ from the paper's −108? | 09a §3, your score definition |
| What would you do next? | 09g |
| Which parts did you write yourself? | All the code: be ready to explain any line |

Self-checks with answers: end of 02, 05, 06, 06b, 07, 08, 09, 09a §9, 09b §10, 09c §10, 09d §5, 09j §9, 09k §8.

## 4. Before you submit

- [ ] Every number in the report traces to a CSV in `results/` through the analysis script.
- [ ] Each table states budget, number of seeds, and what ± means.
- [ ] The paper's numbers are labelled as the paper's, with "score definition unknown".
- [ ] Every reference was opened by you; no invented results or citations.
- [ ] `README.md` in the project reproduces each figure with one command.
- [ ] Code is yours; Claude's 9 Dec `q_learning.py` is not the submitted version.

**Next:** [09g — Where this project can lead](09g-future-path.md)
