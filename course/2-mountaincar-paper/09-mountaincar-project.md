# 09 — Project guide: from the paper to tested hypotheses

> **Goal:** reproduce Table II of Chavali et al. (2022), then test your own ideas with evidence.
> **You need:** [06](../1-foundations/06-sarsa-q-learning.md), [07](../1-foundations/07-evaluation.md), [08](08-discretization-tile-coding.md).
> **Rule:** you write all the project code.

## 1. The project on one page

```mermaid
flowchart LR
    P["Paper<br/>Table II"] --> G["Find the gaps<br/>09a"]
    G --> B["Rigorous baseline<br/>E0, E1"]
    B --> H["Hypotheses<br/>H1, H2, H3"]
    H --> A["A: reward shaping<br/>09d"]
    H --> T["B: tile coding<br/>08"]
    A --> C["Combine<br/>E6"]
    T --> C
    C --> R["Report<br/>09f"]
```

| Mission | Done when |
|---|---|
| 1. random agent | −200 on every episode, and you can say why |
| 2. discretization | the tests of [08](08-discretization-tile-coding.md), section 6, pass |
| 3. Q-learning | the learning curve leaves −200 |
| 4. Table II | 5 configurations, 10 seeds, your score next to the paper's |
| 5. hypotheses H1, H2, H3 | each accepted or rejected with numbers |
| 6. improvement A | shaped and unshaped runs, same budget, original reward |
| 7. improvement B | tiles and grid, same budget, same tuning effort |

**Rule 1.** Finish missions 1 to 5 before you add anything.

**Rule 2.** One shared agent, swappable parts. Then every difference comes from the part you changed.

## 2. The five configurations of Table II

| Changed knob | α | Decay | ε | γ | Paper's score |
|---|---|---|---|---|---|
| baseline | 0.008 | 100 | 0.01 | 0.99 | **−108** |
| decay | 0.008 | 10 | 0.01 | 0.99 | −109 |
| α | 0.05 | 100 | 0.01 | 0.99 | −164 |
| ε | 0.008 | 100 | 0.1 | 0.99 | −166 |
| γ | 0.008 | 100 | 0.01 | 0.55 | −200 |

The paper does not define "decay", "score", the number of episodes or the seeds. You must choose, justify and write down each one.

## 3. Where theory stops

Conditions from [06b](../1-foundations/06b-convergence-and-choice.md), section 3:

| Condition | In this project | Consequence |
|---|---|---|
| every pair updated forever | some cells cannot be reached | they keep their initial value; show them on a map |
| shrinking step sizes | broken if α is constant | Q keeps moving |
| Markov states | broken: cells mix states | no guarantee |

**Rule 3.** You have no proof of convergence. Show it: evaluation curves that flatten, and seeds that agree.

## 4. The hypotheses

| ID | Statement | Comes from |
|---|---|---|
| H1 | the score improves with the number of bins up to some N\*, then gets worse | [08](08-discretization-tile-coding.md), rule 2 |
| H2 | α and ε, one at a time: the final score is best near the paper's floors (α 0.008, ε 0.01) and lower on both sides | [06](../1-foundations/06-sarsa-q-learning.md), section 7; [09k](09k-schedule.md) |
| H3 | the score rises with γ up to 0.99; γ = 0.55 stays clearly below, but still reaches the flag | [02](../1-foundations/02-states-markov-mdp.md), section 6 |
| H-A | energy shaping reaches the threshold in fewer episodes | [09d](09d-reward-shaping.md) |
| H-B | tile coding reaches the threshold in fewer episodes | [08](08-discretization-tile-coding.md) |

**Names.** H1 = bins, H2 = α and ε, H3 = γ: your professor's rule. The old budget hypothesis (H0) is now the optional check E2 of [09c](09c-architecture-roadmap-evaluation.md). These statements are proposals: write your own, dated, in `notes.md` before the runs.

Exact experiments and rejection rules: [09c](09c-architecture-roadmap-evaluation.md).

## 5. How to write a hypothesis

```mermaid
flowchart LR
    K["one knob"] --> M["one metric"] --> B["a fixed budget"] --> S["seeds"] --> R["a rejection rule"] --> D["date, before running"]
```

**Example**

> **H1.** With 50,000 episodes, the final greedy score improves from 6 bins to some N\* and is worse at 24 bins.
> **Test:** only the bins change (6, 8, 12, 18, 24; not 9, because with an odd N the middle velocity cell mixes cars moving left and right). 10 seeds each. 100 fixed start states.
> **Rejected if:** the score keeps improving up to 24, or no pairwise difference survives the Holm correction.

## 6. What your first runs say

From `projects/01-mountaincar-qlearning/notes.md`, seed 42, training episodes:

| Configuration | Episodes | Mean of the last 100 |
|---|---|---|
| random | 10 | −200 |
| paper baseline, α = 0.008 | 500 | −200.0 |
| paper baseline, α = 0.008 | 5,000 | −162.4 |
| α = 0.1 (not in the paper) | 3,000 | −144.3 |

**Read it:** 500 episodes are too few for α = 0.008. The flat line is a budget problem, not a bug. One seed is an indication, not a result.

**Two baselines to beat:** random scores −200. The rule "push in the direction of motion" scores **−119.5** without learning, if it pushes right when the velocity is exactly 0. Pushing left there gives −134.4 (checked on 23 Dec, gymnasium 1.4.0, seeds 10,000 to 10,099).

## 7. Questions to settle before coding

1. What does "decay" mean in your version? ([09k](09k-schedule.md) gives the most likely meaning; [09i](09i-next-level-paper.md), E12, tests several.)
2. What is a score? Recommended: greedy mean over 100 fixed start states.
3. Do you bootstrap on `truncated`? Recommended: yes ([05](../1-foundations/05-td-prediction.md), section 4).
4. Which budget? Same for every method.

## 8. Self-check

1. Which convergence conditions does the project break?
2. Why does γ = 0.55 do worse?
3. Why is tile coding a fair comparison, but a different learning algorithm a less direct one?
4. Which experiment shows that the paper's best α depends on its budget?

<details><summary>Answers</summary>

1. Potentially all three (section 3).
2. Beyond about 10 steps from the flag, every value is within 0.01 of −1/(1 − 0.55) = −2.22 (10 steps away: −(1 − 0.55¹⁰)/0.45 = −2.217). Near and far look almost the same, so update noise easily flips the best action. Almost is not exactly: a pilot still reached the flag (−167 at 50,000 episodes).
3. Tile coding keeps the update rule and changes only the representation. Another algorithm changes several things at once.
4. The optional budget check E2 of 09c: both values of α, at 50,000 and at 200,000 episodes.
</details>

**Source:** [Chavali et al., 2022](https://doi.org/10.1109/MysuruCon55714.2022.9972352), settings extracted in `notes.md`

**Next:** [09a — Paper analysis](09a-paper-analysis-and-strategy.md) · [project hub](README.md)
