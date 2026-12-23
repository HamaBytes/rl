# 09j — Read learning curves, cumulative reward and convergence

> **Question:** you have the CSV files. What do they prove, and how do you write it in the report?
> **You need:** [07](../1-foundations/07-evaluation.md) · [0a](../0-prerequisites/0a-maths-for-rl.md), sections 3 and 6.

## 1. Three curves, three questions

```mermaid
flowchart LR
    T["training CSV"] --> A["A: learning curve<br/>is it improving?"]
    T --> B["B: cumulative reward<br/>how much did learning cost?"]
    E["evaluation CSV"] --> C["C: greedy curve<br/>how good is it, has it settled?"]
```

| Curve | Vertical axis | Use it to say |
|---|---|---|
| **A** *courbe d'apprentissage* | return of each training episode, smoothed | learning speed |
| **B** *récompense cumulée* | sum of all rewards since episode 1 | total cost of learning |
| **C** *évaluation gloutonne* | mean greedy return on fixed starts | final quality and convergence |

**Careful with the words.** "Cumulative reward" has two meanings:

1. the sum **inside one episode** (the return);
2. the sum **over all episodes** (curve B).

State which one you use. The assignment can mean either, so ask, or show both.

## 2. Curve A: smoothing

One episode is noisy. Average the last 100: this is a **moving average**.

**Example.** Window 3, returns −200, −200, −170, −160: first point −190, second point −176.7.

| Window | Effect |
|---|---|
| 10 | still noisy |
| 100 | good default, and it matches Gym's definition over 100 episodes |
| 2,000 | beautiful, but hides collapses |

**Rule 1.** The first smoothed point exists at episode 100, not at episode 1. Place it there.

**Rule 2.** One thin line per seed, or a mean with a band. Say what the band is.

**Phases to recognize:**

| Phase | What you see | What happens |
|---|---|---|
| 1 | flat at −200 | the flag is never reached; values fall cell after cell, and exploration continues |
| 2 | first points above −200 | some episodes succeed; information about the flag spreads backward, about one cell per visit |
| 3 | fast rise | many starts now succeed |
| 4 | noisy plateau | constant α, ε > 0 and mixed cells keep it moving |

**Trap 1.** −200 usually means "not arrived", but not always: a car that reaches the flag exactly at step 200 also scores −200 (6 episodes of your 5,000-episode CSV do). Count successes with `terminated`, never from the return.

**Trap 2.** The mean of −200 and −120 is −160, but no episode scored −160. Always show the **success rate** next to the mean.

## 3. Curve B: read the slope

Curve B always goes down, because each reward is negative. **Only its slope matters.**

```
slope at episode k = mean return around episode k
```

**Example.** B goes from −1,000,000 to −1,150,000 in 1,000 episodes. Slope = −150,000 / 1,000 = **−150 per episode**.

| Shape | Meaning |
|---|---|
| straight line, slope −200 | nothing learned |
| becomes less steep | learning |
| straight again, slope −130 | plateau at −130 |

**Compare two agents.** The vertical gap at the end is the number of steps that one agent saved during all its learning. An agent can end with the same final score and still have a better curve B, because it learned earlier.

## 4. Curve C: has it converged?

**Theory gives no guarantee here** ([09b](09b-theory-for-the-project.md), section 8). So you define a test, **before** you run:

```mermaid
flowchart TD
    A{"Is the greedy curve flat?<br/>last 10 evaluations vs<br/>the 10 before: gap < 5"} -- no --> N["not converged at this budget"]
    A -- yes --> B{"Do the seeds agree?<br/>report the std"}
    B -- no --> U["each run settles,<br/>but at different levels"]
    B -- yes --> C{"Is the threshold reached<br/>and kept 3 times?"}
    C -- yes --> S["stable and solved"]
    C -- no --> P["stable, but not solved"]
```

The numbers 10, 5 and 3 are proposals. Choose yours and write them down.

**Three different things are called "convergence":**

| What settles | Measure | Remark |
|---|---|---|
| the score | curve C | what the user sees |
| the policy | share of visited cells whose best action changed since the last evaluation | often settles before the values |
| the values | largest \|change of Q\| over 1,000 episodes | with a constant α it never reaches exactly 0 |

**Rule 3.** A small change of Q does not prove convergence when α is small. With α = 0.008, each update moves Q by less than 1% of its error. The table moves slowly even when it is completely wrong.

**Rule 4.** A plateau is not the optimum. It can be the limit of your grid, of your budget or of your exploration.

## 5. From symptom to cause

| You see | Possible causes | Test that separates them |
|---|---|---|
| flat at −200 to the end | budget too small, bug, γ too small | α = 0.1 for 3,000 episodes: if it learns, the code is fine and the budget was too small |
| rise, then fall | α too large, or cells mix states | divide α by 5; then try more bins |
| seeds at −120 and −190 | training luck, too few episodes | longer budget for all the seeds |
| training worse than greedy | exploration during training | normal; compare the gap at ε = 0.01 and 0.1 |
| greedy worse than training | the greedy policy is stuck in a cell where the random actions helped | look at failed starts, one trajectory each |
| score stops at about −150 | grid too coarse | bins sweep (E3) |

## 6. Compare with the paper

| Paper | Its meaning | Yours |
|---|---|---|
| "Score −108" | not defined | define it: mean of 100 greedy episodes |
| curves, averages from about −135 to −185 | averages during training; the paper does not explain the averaging clearly enough to copy it | your curve A, with its window written in the caption |
| one value per configuration | no spread | mean and interval over 10 seeds |

**Rule 5.** If your number differs from the paper, do not write "our result is bad". Give your definition, your budget, your interval, then the possible causes.

## 7. Write it: four sentences per figure

1. **What** is shown. 2. **What you see**, with numbers. 3. **Why**, with theory. 4. **So what**.

Model in French. The brackets are for **your** numbers:

> La figure [n] présente le retour moyen par épisode (moyenne mobile sur 100 épisodes, 10 graines, bande : intervalle de confiance à 95 %). Avec α = 0,05, la courbe quitte −200 vers l'épisode [k₁], contre [k₂] pour α = 0,008. Cet écart est cohérent avec la théorie : un pas d'apprentissage plus petit corrige une fraction plus faible de l'erreur à chaque visite. À budget égal, le classement des deux valeurs dépend donc du nombre d'épisodes, que l'article ne précise pas.

| English | French |
|---|---|
| learning curve | courbe d'apprentissage |
| cumulative reward | récompense cumulée |
| moving average | moyenne mobile |
| seed | graine aléatoire |
| plateau | palier |
| budget | budget d'entraînement (nombre d'épisodes) |
| greedy policy | politique gloutonne |
| learning rate | taux d'apprentissage |
| bin | intervalle de discrétisation |
| spread | dispersion |

## 8. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | moving average | the example of section 2 |
| 2 | curve B | its last value = sum of the reward column |
| 3 | slope of B | equal to the moving average at the same episode |
| 4 | mean and interval over the seeds | same episodes aligned; no seed dropped |
| 5 | convergence test of section 4 | a list "converged / not" per seed |
| 6 | two horizontal lines on curve C | −110 (solved) and −119.5 (rule "push with the motion") |

## 9. Check yourself

1. B falls by 12,000 in 100 episodes. Mean return?
2. Half of the episodes succeed in 120 steps and half fail. Mean return? What must you show with it?
3. The largest change of Q is 0.001. Converged?
4. Agents X and Y both end at −125, but X has a better curve B. What is true?

<details><summary>Answers</summary>

1. −120.
2. −160. Show the success rate, 50%.
3. Not proven: it can also mean a small α or cells that are no longer visited.
4. X learned earlier, with the same final quality.
</details>

**Next:** [09d — Reward shaping](09d-reward-shaping.md) · [project hub](README.md)
