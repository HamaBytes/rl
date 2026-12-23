# 09a — Paper analysis and strategy

> **Question:** what does the paper prove, what does it not prove, and what should you do about it?
> **Paper:** Chavali, Kandavalli, Sugash T M and Amudha, *Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization*, IEEE MysuruCon 2022. [DOI](https://doi.org/10.1109/MysuruCon55714.2022.9972352)

## 1. Verdict

| Question | Answer |
|---|---|
| Is the method new? | No. Grid + Q-learning + ε-greedy is the textbook method |
| Is the result plausible? | Yes. A grid can get near −110 |
| Can you reproduce it exactly? | No. Key settings are missing |
| Is it useful to you? | Yes. A rigorous reproduction is already a contribution |

## 2. What the paper claims

1. A "novel algorithm": Q-learning on a 12 × 12 grid, 3 actions.
2. Best score −108, close to the −110 threshold.
3. Tuning of α, γ, ε and "decay", one at a time (Table II).
4. Better memory and time than SARSA (Table III, without numbers).

## 3. The twelve problems

**Group 1: you cannot reproduce it**

| # | Problem | Where |
|---|---|---|
| 1 | decay, episodes, score, seeds, initial Q, terminal handling: not defined | §IV-V |
| 2 | two incompatible grids: rounding to 0.1 and 0.01 gives about 19 × 15 cells, but N = 12 gives 12 × 12 | §IV.A, §IV.B |
| 3 | the update with α and the TD error is never written; Eq. (1) is a Bellman equation | §IV.C |
| 6 | an energy reward is described but never defined or tested | §III, §IV.B |

**Group 2: wrong statements**

| # | Paper | Fact |
|---|---|---|
| 4 | Q-values described as probabilities | they are expected returns |
| 5 | start position "0.521"; the episode ends at the top | start in [−0.6, −0.4]; it also ends after 200 steps |
| 11 | "Temporal Difference 3 (TD3)" as future work | TD3 = Twin Delayed DDPG, for **continuous** actions; not for MountainCar-v0 |

**Group 3: conclusions without evidence**

| # | Problem | Why it fails |
|---|---|---|
| 7 | "best with the lowest decay", but the best row has decay 100 | −108 and −109 from one run each: the gap may be pure noise |
| 8 | "close to the threshold" | "solved" is a mean over 100 episodes; Figures 3-7 show averages near −135 to −185 |
| 9 | Table III compares with SARSA in words only | no measurement |
| 10 | training time from 1 h 42 to 8 h 46 | the budgets probably differ; not explained |
| 12 | related work about the Viterbi algorithm and eye gaze | the standard Mountain Car references are absent |

**Clue for problem 2.** The same rounding scheme (position × 10, velocity × 100) appears in Strobel (2022), who credits a 2019 tutorial by G. Hayes. It gives 19 × 15 × 3 = 855 state-action pairs.

**Clue for problem 1.** A public MountainCar code from 2018 uses the paper's exact knob names (`buckets=(12, 12)`, `decay`, `min_lr`, `min_epsilon`). There, "decay" is the episode where a log-shaped fall of α and ε starts. This is a GUESS about the paper, not proof. Formula and numbers: [09k](09k-schedule.md).

## 4. What is right in the paper

- The table is tiny: 12 × 12 × 3 = 432 numbers.
- γ = 0.55 fails, as theory predicts: 0.55¹⁰⁰ ≈ 10⁻²⁶.
- Energy is the right physical idea. It only needs a correct form ([09d](09d-reward-shaping.md)).

## 5. The strategy

```mermaid
flowchart TD
    A["12 problems"] --> B["Stage 1: rigorous baseline<br/>define everything, 10 seeds"]
    B --> C{"Baseline trusted?<br/>tests pass, seeds agree"}
    C -- no --> B
    C -- yes --> D["Stage 2: improvement A<br/>energy shaping"]
    C -- yes --> E["Stage 3: improvement B<br/>tile coding"]
    D --> F["Claims with intervals and tests"]
    E --> F
```

| Stage | Answers problems | Evidence |
|---|---|---|
| baseline | 1, 2, 3, 5, 7, 8, 10 | Table II with 10 seeds |
| A: shaping | 6 | episodes to the threshold, original reward |
| B: tile coding | 2 | same budget, same tuning effort |
| optional SARSA | 9 | a Table III with numbers |

**Rule 1.** Do not make "random vs Q-learning vs SARSA" the headline. Random is a floor, not a method. With ε = 0.01, SARSA and Q-learning make almost the same updates.

## 6. Options considered

| Part | Choice | Alternatives and why not first |
|---|---|---|
| state | grid, then tile coding | adaptive grids: more complex, future work |
| exploration | zeros + small ε | count-based bonus: one more knob |
| reward | potential-based shaping | free bonus: can change the task |
| tuning | one knob + one small grid α × budget | automatic search: too much for 4 knobs |
| step size | constant, and a per-visit version | see [06b](../1-foundations/06b-convergence-and-choice.md), section 3 |

## 7. How to criticise in a report

**Rule 2.** Fact, consequence, your answer. No adjectives.

> "The paper reports −108 without the number of runs (Table II). The 1-point gap with the second row therefore cannot be interpreted. We use 10 seeds and report 95% intervals."

## 8. References

- [Chavali et al., 2022](https://doi.org/10.1109/MysuruCon55714.2022.9972352)
- [Fujimoto et al., 2018, TD3: *Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477)
- [Gym leaderboard, definition of "solved"](https://github.com/openai/gym/wiki/Leaderboard)
- Full list: [09e](09e-related-implementations.md) and [09h](09h-research-update-2026-12-14.md)

The paper's statements come from your reading of the PDF (8 and 13 Dec 2026). The PDF is not in this repository, so this rewrite did not check them again. Check page numbers before you quote.

## 9. Check yourself

1. The paper gives −108 for decay 100 and −109 for decay 10. Why can you not rank them?
2. The paper describes two incompatible grids. How many cells has each one?
3. Why is TD3 the wrong future work for MountainCar-v0?
4. Write problem 9 (Table III) with rule 2: fact, consequence, your answer.

<details><summary>Answers</summary>

1. One run each, no spread given. A gap of 1 point can be pure noise.
2. Rounding to 0.1 and 0.01 gives about 19 × 15 = 285 cells. N = 12 gives 12 × 12 = 144.
3. TD3 needs continuous actions. MountainCar-v0 has 3 discrete actions.
4. Example: "Table III compares Q-learning with SARSA in words only. The claim cannot be checked. We measure both with the same seeds and budget, or we do not repeat the claim."
</details>

**Next:** [09b — Theory for the project](09b-theory-for-the-project.md) · [project hub](README.md)
