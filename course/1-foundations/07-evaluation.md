# 07 — Evaluating an agent

> **Question:** how do you prove that an agent learned, and that A is better than B?
> **You need:** [06](06-sarsa-q-learning.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), section 6.

## 1. Separate training from testing

```mermaid
flowchart LR
    subgraph T["Training: one run per seed"]
        A["ε > 0<br/>updates ON"] --> B["frozen policy"]
    end
    subgraph E["Evaluation"]
        B --> C["ε = 0<br/>updates OFF<br/>fixed start seeds"]
        C --> D["one score per training seed"]
    end
    D --> S["mean, interval, comparison"]
```

| # | Rule | Reason |
|---|---|---|
| 1 | test with ε = 0 and no update | random actions hide what the agent knows |
| 2 | compare with a random policy | a score alone means nothing |
| 3 | compare with the optimum if you can compute it | it shows how much is left to gain |
| 4 | train with several seeds | one run can be lucky |
| 5 | change one knob at a time | otherwise you cannot name the cause |
| 6 | use the same test start states for every method | removes luck from the comparison |

## 2. Two different kinds of noise

**Rule 7.** Do not mix them up.

| Noise | Comes from | Reduced by |
|---|---|---|
| test noise | few test episodes | more test episodes |
| training noise | luck during learning | more training **seeds** |

10,000 test episodes of one trained agent tell you nothing about the next training run.

## 3. Test noise: how many episodes?

**Idea.** A success rate is a coin-flip average. Four times more episodes give half the noise.

```
SE = √( p·(1 − p) / n )
```

- **p**: measured success rate. **n**: test episodes. **SE**: standard error, the typical size of the luck.

**In plain words.** Toss a fair coin 10 times: 7 heads is normal. Toss it 1,000 times: 700 heads is not. SE tells you which gap from the truth is still normal. The √ is why precision is expensive: half the noise costs 4 times more episodes.

**Example.** p = 0.74, n = 100:

1. p(1 − p) = 0.74 × 0.26 = 0.1924
2. 0.1924 / 100 = 0.001924
3. √0.001924 = **0.044**, so ±4.4 points

With n = 1,000: **±1.4 points**.

![Standard error against the number of test episodes](../assets/06-standard-error.png)

**Rule 8.** For a single number, read a 95% interval as about ±2 SE. With n = 100, "74%" means "somewhere from 65% to 83%".

## 4. Training noise: confidence interval over seeds

**Idea (bootstrap interval; not the bootstrapping of [05](05-td-prediction.md)).** You have 10 scores. Draw 10 of them at random *with replacement* and average. Repeat 10,000 times. The middle 95% of those averages is the interval.

**Build it yourself.**

1. Draw a matrix of 10,000 rows × 10 scores, with replacement.
2. Average each row.
3. Read the 2.5th and the 97.5th percentiles of the 10,000 averages.

**Trap.** With 3 to 5 seeds a bootstrap interval is too narrow to trust. Use at least 10 seeds for a claim.

## 5. Is A better than B?

**Idea (permutation test).** If A and B were the same method, the labels would not matter. Shuffle the labels many times. Count how often the shuffled gap is at least as big as the real one. That share is the **p-value**.

**Build it yourself.**

1. Real gap = |mean(A) − mean(B)|.
2. Put all scores in one list and shuffle it.
3. The first half plays A, the rest plays B. Compute the gap again.
4. Repeat 10,000 times and count the gaps ≥ the real one.
5. p = (count + 1) / (10,000 + 1). The +1 avoids the impossible answer "p = 0".

**Example** (made-up scores, 10 seeds each):

| Method | Scores of the 10 seeds | Mean | 95% interval |
|---|---|---|---|
| A | −128 −131 −125 −140 −127 −133 −129 −126 −135 −130 | −130.4 | [−133.2, −127.9] |
| B | −121 −126 −119 −138 −120 −124 −123 −118 −129 −122 | −124.0 | [−127.8, −121.0] |

Permutation test of A against B: **p = 0.017**. This is the exact value, computed over all 184,756 ways to split the 20 scores into two groups of 10. With 10,000 random shuffles your build should give between about 0.015 and 0.019.

**Read it:** the gap is 6.4 points and p ≈ 0.017. Luck alone would give such a gap about 1.7% of the time.

```mermaid
flowchart TD
    A["Gap between A and B"] --> B{"p < 0.05 after<br/>correction?"}
    B -- no --> N["No evidence of a difference.<br/>This is not proof of equality."]
    B -- yes --> C{"Gap larger than the<br/>threshold you fixed before?"}
    C -- no --> S["Real but too small to matter"]
    C -- yes --> Y["Report an improvement"]
```

**Rule 9 (Holm correction).** With several comparisons, sort the p-values from small to large. Compare the smallest with 0.05/m, the next with 0.05/(m−1), and so on. Stop at the first failure.

**Example.** p = 0.01, 0.03, 0.04 (m = 3). 0.01 < 0.0167: pass. 0.03 > 0.025: stop. Only the first comparison counts.

**Rule 10.** Two 95% intervals can overlap while the difference is still significant. Test the difference itself.

## 6. What to report

| Metric | Says |
|---|---|
| mean return | overall quality |
| success rate | how often the goal is reached |
| episodes to a threshold | learning speed |
| spread between seeds | reliability |
| IQM (mean of the middle 50% of runs) | quality, robust to a few extreme runs |

**Rule 11.** Say what "±" means: standard deviation, standard error, or 95% interval.

## 7. MountainCar specifics

| Item | Meaning |
|---|---|
| return | −(number of steps). Return and length are the **same** metric |
| success | share of test episodes that end with `terminated`, including a flag reached exactly at step 200 |
| "solved" | mean return ≥ −110 over 100 consecutive episodes (Gym leaderboard) |
| random policy | −200 |
| push in the direction of motion | **−119.5** over 100 test starts, if it pushes right when v = 0 (pushing left there: −134.4) |

**Read the last line:** a one-line rule without learning already gets −119.5. A learned policy that scores −130 is worse than that rule. Put both baselines in your table.

Full protocol: [09c](../2-mountaincar-paper/09c-architecture-roadmap-evaluation.md).

## 8. Diagnosis

| Symptom | Likely cause | First fix |
|---|---|---|
| flat at the baseline | goal never reached | more exploration, more episodes |
| rises, then swings or falls | α too large | smaller α |
| seeds disagree | high variance or too short training | more episodes; report every seed |
| great score, strange behaviour | the reward is being exploited | watch a video; check the reward |

## 9. Robotics link

On hardware, 10 seeds × 100 trials is rarely possible. Then test in simulation with many seeds, run fewer trials on the robot, and publish every trial, including failures.

## 10. Exercises

1. p = 0.5. How many test episodes for SE = 0.01?
2. Agent A: 74% on 100 episodes. Agent B: 70% on 100 episodes. Is A better?
3. You test 5 hypotheses and get p = 0.012, 0.2, 0.04, 0.6, 0.03. Which survive Holm?
4. A paper reports "−108" from one run. Name three missing pieces of information.

<details><summary>Answers</summary>

1. 0.25 / n = 0.0001, so n = 2,500.
2. No evidence. Each SE is about 4.5 points, so the SE of the difference is about 6.3 points, larger than the 4-point gap.
3. None: the smallest, 0.012, must be below 0.05/5 = 0.01.
4. Number of seeds, how the score is computed (best, last, average), and whether it is training or greedy evaluation.
</details>

## Cheat sheet

- Train with noise, test without.
- More episodes cut test noise; more seeds cut training noise.
- SE = √(p(1−p)/n).
- Bootstrap for intervals, permutation for comparisons, Holm for many.

**Sources:** [Henderson et al., 2018, *Deep RL that Matters*](https://arxiv.org/abs/1709.06560) · [Agarwal et al., 2021, *Deep RL at the Edge of the Statistical Precipice*](https://arxiv.org/abs/2108.13264) · [Gym leaderboard](https://github.com/openai/gym/wiki/Leaderboard)

**Next:** [07b — Review](07b-review.md) · project track: [08 — Discretization](../2-mountaincar-paper/08-discretization-tile-coding.md)
