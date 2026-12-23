# 09k — The schedule: how α and ε shrink during training

> **Question:** what does the paper's "decay" do, and how does `schedule(ep, decay, floor)` turn an episode number into α and ε?
> **You need:** [06 §7](../1-foundations/06-sarsa-q-learning.md) (the three knobs) · [06b §3](../1-foundations/06b-convergence-and-choice.md) (convergence conditions) · [0a §9](../0-prerequisites/0a-maths-for-rl.md) (logarithm, half-life).
> **New words:** schedule, cap, floor.
> **Build step:** 0b in `PROGRESS.md`. You write the code. This page has none.

## 1. The idea

+
A **schedule** is a function: episode number in, rate out. It makes α and ε big at the start and small at the end.

| Moment | Q-table | ε (exploration) | α (step size) |
|---|---|---|---|
| start | empty or wrong | big: try every action | big: replace bad values fast |
| end | mostly right | small: use what you learned | small: stop jumping on noise |

## 2. The formula

$$\text{rate}(e) = \max\Big(\text{floor},\ \min\big(1,\ 1 - \log_{10}(e/\text{decay})\big)\Big)$$

- **e**: the episode number, counted **from 1**.
- **decay**: the paper's knob (100 for the baseline, 10 in the last row of Table II). It is the number of episodes spent at rate 1.
- **floor**: the lowest value allowed. The paper's α is 0.008 and its ε is 0.01, so those are the floors.
- **log₁₀(x)**: the power of 10 that gives x. log₁₀(1) = 0, log₁₀(10) = 1, log₁₀(0.1) = −1, log₁₀(3) ≈ 0.477.

Read it from the inside out:

1. **e / decay** counts how many "decays" have passed.
2. **1 − log₁₀(e / decay)** is the curve: it equals 1 at e = decay and 0 at e = 10 × decay.
3. **min(1, …)** is the **cap**. Before e = decay the curve is above 1. ε is a probability, so it cannot pass 1. An α above 1 jumps past the target.
4. **max(floor, …)** is the **floor**. After 10 × decay the curve goes negative. The floor keeps a little exploration and a little learning forever.

**Where it comes from (GUESS, not proof).** The paper never writes it. A public MountainCar agent has the paper's exact knobs and uses this formula for both α and ε: `get_learning_rate` and `get_epsilon` in [init-22/Mountaincar-v0-using-Q-learning](https://github.com/init-22/Mountaincar-v0-using-Q-learning). The old IsaacPatole link now opens that repo. It writes `(t + 1) / decay` with t from 0, which is e from 1. Its own defaults differ: decay 25, both floors 0.1, γ = 1.

## 3. Worked example: decay = 100, floor = 0.008

Fill this table **by hand** before you code. Every value was checked by computer.

| e | e / decay | log₁₀ | 1 − log₁₀ | after min then max |
|---|---|---|---|---|
| 1 | 0.01 | −2 | 3 | **1** (cap) |
| 100 | 1 | 0 | 1 | **1** |
| 200 | 2 | 0.301 | 0.699 | **0.699** |
| 300 | 3 | 0.477 | 0.523 | **0.523** |
| 981 | 9.81 | 0.9917 | 0.0083 | **0.0083** (last value above the floor) |
| 982 | 9.82 | 0.9921 | 0.0079 | **0.008** (floor) |

**What it means.** For 100 episodes the agent plays at random (ε = 1), and each update overwrites Q(s,a) with its target (α = 1). The rate is halved at e = 316. It sits on the floor from e = 982 for α and from e = 978 for ε (floor 0.01). With decay = 10 these become e = 99 and e = 98.

![Schedule for decay 100 and decay 10, on a linear and on a log axis](../assets/09k-schedule.png)

Panel B shows why the formula uses log₁₀. On a log axis the falling part is a straight line, from (decay, 1) down to (10 × decay, 0).

## 4. Where it sits in the training loop

```mermaid
flowchart TD
    S["start of episode e<br/>(e = 1, 2, 3, ...)"] --> R["α = schedule(e, decay, α floor)<br/>ε = schedule(e, decay, ε floor)"]
    R --> E["reset the env: s = start cell"]
    E --> A["choose a: ε-greedy, uses ε"]
    A --> P["env.step(a): r, s′"]
    P --> U["update Q(s, a): uses α"]
    U --> D{"terminated or<br/>truncated?"}
    D -- no --> A
    D -- yes --> N["e = e + 1"] --> S
```

**Rule 1.** Call it once per episode, at the top of the episode loop. Never call it inside the step loop.

**Rule 2.** Use one function with two calls and two floors, one for α and one for ε.

## 5. Two other schedules you will meet

| Schedule | Rate after... | Example | Where you meet it |
|---|---|---|---|
| **Paper (log)** | e episodes: formula above | 1 until e = 100, 0.523 at 300, floor at 982 | this paper, the init-22 code |
| **Exponential** | n episodes: d^n, if ε is multiplied by d after each episode | d = 0.995: 0.606 after 100 episodes, halved every 138, floor 0.01 after 919 | very common for ε in tutorials and in deep RL code ([11](../3-beyond-tables/11-dqn.md)) |
| **Per visit** | n visits of this (s, a): 1/n^ω | ω = 0.8: 1, then 0.574, 0.158 (n = 10), 0.025 (n = 100) | convergence theory ([06b §3](../1-foundations/06b-convergence-and-choice.md)). Needs a visit counter the size of Q |

**Exponential, worked.** 0.995^100 = 0.606. Half-life: n = ln 0.5 / ln 0.995 ≈ **138** episodes, the same calculation as [0a §9](../0-prerequisites/0a-maths-for-rl.md).

**Per visit, worked.** With ω = 1, α = 1/n turns Q(s,a) into the plain average of the targets seen in that cell, as in [01](../1-foundations/01-bandits.md).

Which ones meet the condition on step sizes of 06b §3 (Σα = ∞ **and** Σα² < ∞)?

| Schedule for α | Σα = ∞? | Σα² < ∞? | Guarantee? |
|---|---|---|---|
| paper, floor > 0 | yes | no: α stays at 0.008 forever | no, it acts like a constant α |
| paper, floor = 0 | no: α = 0 after 10 × decay | yes | no, learning stops |
| exponential, no floor | no: sum = 1/(1 − d) = 200 for d = 0.995 | yes | no, learning stops |
| 1/n^ω, ½ < ω ≤ 1 | yes | yes | **yes**, if every pair keeps being visited |

**Why "per visit" is better in theory.** Take a cell first reached at episode 5,000. Per visit, its first update uses α = 1. Per episode, it uses 0.008: a step 125 times smaller.

**For ε** the theory asks less: every pair must keep being tried. A floor above 0 does that.

## 6. Traps

| Trap | What happens | Defence |
|---|---|---|
| episode counted from 0 | log₁₀(0): `math.log10` raises an error, `np.log10` gives −inf | pass episode + 1 |
| called at every step | with decay 100 the floor arrives at step 982, inside episode 5 | once per episode (Rule 1) |
| `e // decay` instead of `e / decay` | 50 // 100 = 0, then log₁₀(0) | true division `/` |
| one floor for both | ε gets 0.008 instead of 0.01 | two calls, two floors (Rule 2) |
| test with `==` | 0.5229 is not 0.523 | compare with a tolerance, e.g. 1e-3 |
| decay missing from the file name | the decay-10 run overwrites the decay-100 run | put decay in the name |

## 7. What it means for Table II

After the floor, decay changes nothing. With the planned budget of 50,000 episodes, the baseline row (decay 100) and the "decay down" row (decay 10) run the same algorithm for **98%** of training. Only the first 982 episodes differ.

So expect close final scores. The paper reports −108 and −109. One point of difference with no repeated runs is probably noise ([09a](09a-paper-analysis-and-strategy.md)).

## 8. Checks for your code

| Call | Expected | What it tests |
|---|---|---|
| schedule(1, 100, 0.01) | 1 | the cap |
| schedule(100, 100, 0.01) | 1 | the end of the flat part |
| schedule(300, 100, 0.008) | ≈ 0.523 | the curve |
| schedule(981, 100, 0.008) | ≈ 0.0083 | just above the floor |
| schedule(982, 100, 0.008) | 0.008 | the floor |
| schedule(99, 10, 0.008) | 0.008 | the floor with decay 10 |

## 9. Pour le rapport (Méthodologie)

Adapt this paragraph. Keep the word "hypothèse": the formula is not proven.

> **Décroissance de α et de ε.** L'article mentionne un paramètre « decay » (100 ou 10 dans le Tableau II) sans en donner la formule. Nous faisons l'hypothèse qu'il s'agit de celle d'une implémentation publique de MountainCar qui possède exactement les mêmes paramètres que l'article (grille 12 × 12, taux minimal, ε minimal, decay) : taux(e) = max(plancher, min(1, 1 − log₁₀(e / decay))), où e est le numéro de l'épisode compté à partir de 1. La même formule sert pour α et pour ε ; seuls les planchers diffèrent (α_min = 0,008 et ε_min = 0,01, les valeurs de l'article). Le taux vaut 1 pendant les « decay » premiers épisodes, décroît ensuite de façon logarithmique, puis atteint le plancher vers l'épisode 980 pour decay = 100 (vers l'épisode 98 pour decay = 10). Avec un budget de 50 000 épisodes, les deux configurations qui ne diffèrent que par decay suivent donc le même algorithme pendant 98 % de l'entraînement.

## Remember

1. The schedule maps an episode number to a rate, and it runs once per episode.
2. 1 for the first `decay` episodes, a log fall, then the floor from about 10 × decay.
3. The cap keeps ε a probability. The floor keeps exploring and learning.
4. No schedule that ends on a constant floor gives a convergence guarantee. Only 1/n^ω, counted per visit, does.
5. The meaning of "decay" is your hypothesis, so say so in the report.

## Sources

- Chavali et al., MysuruCon 2022: §IV.B ("decay factor") and Table II, as recorded in `projects/01-mountaincar-qlearning/notes.md`.
- [init-22/Mountaincar-v0-using-Q-learning](https://github.com/init-22/Mountaincar-v0-using-Q-learning), file `Qlearning_for_Mountaincar.py`, read on 23 Dec 2026.
- Course pages [01](../1-foundations/01-bandits.md), [06b](../1-foundations/06b-convergence-and-choice.md), [0a](../0-prerequisites/0a-maths-for-rl.md).

**Back:** [project hub](README.md) · [09b, theory](09b-theory-for-the-project.md) · [09c, plan](09c-architecture-roadmap-evaluation.md)
