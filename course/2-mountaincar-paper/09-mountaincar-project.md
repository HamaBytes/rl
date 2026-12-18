# 09 — Project guide: from the paper to tested hypotheses

> **Goal:** reproduce Table II of Chavali et al. (2022), then test your own ideas with evidence.
> **You need:** [06](../1-foundations/06-sarsa-q-learning.md), [07](../1-foundations/07-evaluation.md), [08](08-discretization-tile-coding.md).
> **Rule:** you write all the project code.

## 1. The project on one page

```mermaid
flowchart LR
    P["Paper<br/>Table II"] --> G["Find the gaps<br/>09a"]
    G --> B["Rigorous baseline<br/>E0, E1"]
    B --> H["Hypotheses<br/>H0, H1, H2"]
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
| 5. hypotheses H0, H1, H2 | each accepted or rejected with numbers |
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
| H0 | α = 0.05 beats 0.008 with few episodes; the gap shrinks or reverses with more | [06](../1-foundations/06-sarsa-q-learning.md), section 7 |
| H1 | the score improves with the number of bins up to some N\*, then gets worse | [08](08-discretization-tile-coding.md), rule 2 |
| H2 | γ = 0.55 never reaches the flag | [02](../1-foundations/02-states-markov-mdp.md), section 6 |
| H-A | energy shaping reaches the threshold in fewer episodes | [09d](09d-reward-shaping.md) |
| H-B | tile coding reaches the threshold in fewer episodes | [08](08-discretization-tile-coding.md) |

Exact experiments and rejection rules: [09c](09c-architecture-roadmap-evaluation.md).

## 5. How to write a hypothesis

```mermaid
flowchart LR
    K["one knob"] --> M["one metric"] --> B["a fixed budget"] --> S["seeds"] --> R["a rejection rule"] --> D["date, before running"]
```

**Example**

> **H1.** With 50,000 episodes, the final greedy score improves from 6 bins to some N\* and is worse at 24 bins.
> **Test:** only the bins change (6, 9, 12, 18, 24). 10 seeds each. 100 fixed start states.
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

**Two baselines to beat:** random scores −200. The rule "push in the direction of motion" scores **−119.5** without learning.

## 7. Questions to settle before coding

1. What does "decay" mean in your version? ([09i](09i-next-level-paper.md), E8, tests several meanings.)
2. What is a score? Recommended: greedy mean over 100 fixed start states.
3. Do you bootstrap on `truncated`? Recommended: yes ([05](../1-foundations/05-td-prediction.md), section 4).
4. Which budget? Same for every method.

## 8. Self-check

1. Which convergence conditions does the project break?
2. Why is γ = 0.55 hopeless here?
3. Why is tile coding a fair comparison, but a different learning algorithm a less direct one?
4. Which experiment shows that the paper's best α depends on its budget?

<details><summary>Answers</summary>

1. Potentially all three (section 3).
2. Beyond about 10 steps from the flag every state has the value −2.22. Near and far look the same.
3. Tile coding keeps the update rule and changes only the representation. Another algorithm changes several things at once.
4. H0: both values of α, at 50,000 and at 200,000 episodes.
</details>

**Source:** [Chavali et al., 2022](https://doi.org/10.1109/MysuruCon55714.2022.9972352), settings extracted in `notes.md`

**Next:** [09a — Paper analysis](09a-paper-analysis-and-strategy.md) · [project hub](README.md)
