# 09c — Architecture, build order and evaluation plan

> **Use:** the engineering reference of the project: what to build, in which order, how to prove it works.
> **Rule:** modules are described in words. You write the code.

# Part I. Architecture

## 1. Data flow

```mermaid
flowchart LR
    CFG["config + seed"] --> TR["train"]
    subgraph Agent
        REP["representation<br/>grid or tiles"] --> AG["agent<br/>ε-greedy + update"]
        SH["shaping<br/>off or energy"] --> AG
        SC["schedules<br/>α, ε"] --> AG
    end
    TR <--> AG
    TR -- "every 1,000 episodes" --> EV["evaluate<br/>greedy, no update"]
    TR --> CSV1["training CSV"]
    EV --> CSV2["evaluation CSV"]
    CSV1 --> AN["analysis"]
    CSV2 --> AN
    AN --> FIG["figures, tables"]
```

| # | Principle | Why |
|---|---|---|
| 1 | one update rule, swappable parts | a difference comes from the part, not from a second implementation |
| 2 | the config holds every setting and is saved with the results | you can rerun it |
| 3 | training writes data, analysis makes figures | every number can be traced |
| 4 | all randomness comes from stored seeds | same seed, same file |

## 2. Modules

| Module | Input → output |
|---|---|
| representation | observation → list of active indices (1 for a grid, n for tiles) |
| shaping | (s, s', terminated) → extra reward; used only in the update |
| schedules | episode or visit count → α, ε |
| agent | active indices → action; transition → weight update of (α/n)·δ |
| train | config, seed → two CSV files |
| evaluate | weights, fixed start seeds → mean return, success rate |
| analysis | all CSV files → intervals, tests, figures |

**Rule 1.** Grid and tiles share one interface: "which indices are active?". The agent never knows which one it uses.

## 3. Tests to write first

| Test | Passes when |
|---|---|
| grid edges | corners and one hand-computed point give the right cell |
| tile count | always n active indices, all in range |
| tiles = grid | one tiling, no shift: same index as the grid |
| neighbours | two close states share most tiles |
| telescoping | γ = 1: the shaping terms of an episode add up to Φ(end) − Φ(start) |
| flag | `terminated`: shaping term = −Φ(s) |
| value range | without shaping, all values in [−100, 0] |
| tie-break | a row of zeros gives each action about 1/3 of the time |
| reproducible | same config and seed → identical CSV |
| evaluation is passive | weights are identical before and after |

# Part II. Build order

```mermaid
flowchart LR
    S1["1 grid, agent,<br/>train, CSV"] --> S2["2 evaluator"] --> S3["3 runner<br/>E0, E1"] --> S4["4 analysis"]
    S4 --> S5["5 shaping<br/>E4"]
    S4 --> S6["6 tiles<br/>E5"]
    S5 --> S7["7 E6, E2, E3"]
    S6 --> S7
    S7 --> S8["8 all figures"]
```

**Rule 2.** Do not start a stage while a test of the previous one fails.

**If time is short,** keep this order: E1, E4, E5, E3, E2, E6, E7.

# Part III. Evaluation plan

## 4. Fixed protocol

| Item | Setting |
|---|---|
| environment | MountainCar-v0, gymnasium 1.4.0, 200 steps |
| training seeds | 0 to 9 |
| test start states | seeds 10,000 to 10,099, the same for every method |
| budget | 50,000 episodes per run |
| evaluation | every 1,000 episodes, 100 greedy episodes (10% extra) |
| reward reported | original, −1 per step |

**Compute.** Measured on 13 Dec: about 140 episodes/s per core, so about 6 min per run of 50,000 episodes. 50 runs take about 5 h on one core. Time one run on your machine first.

## 5. Metrics

| Metric | Definition |
|---|---|
| **final score** (primary) | mean of the last 5 evaluations of a run, then over seeds |
| **episodes to threshold** (primary) | first evaluation ≥ −110 that stays ≥ −110 for the next 2 |
| success rate | share of test episodes with `terminated` |
| area under the curve | mean of all evaluations: one number for speed |
| stability | standard deviation of the final score over seeds |

**Rule 3.** A run that never reaches the threshold is reported as "not reached". Never drop it.

## 6. Decision rule

1. 95% bootstrap interval over the 10 seeds.
2. Permutation test on the difference of means.
3. Holm correction inside each experiment.
4. Improvement = corrected p < 0.05 **and** gap above the size fixed before running (proposal: 5 points).

Overlapping intervals alone do not reject a difference ([07](../1-foundations/07-evaluation.md), rule 10). Older versions of this page used that shortcut; use the test.

## 7. Experiments

| ID | Question | Configurations | Seeds | Runs |
|---|---|---|---|---|
| E0 | baselines | random; push in the direction of motion (−119.5 expected) | – | evaluation only |
| E1 | Table II | 5 configurations | 10 | 50 |
| E2 | H0, budget | α = 0.008 and 0.05, 200,000 episodes | 3 | 6 long |
| E3 | H1, bins | 6, 9, 12, 18, 24 | 10 | 50 |
| E4 | H-A, shaping | 3 values of c | 10 | 30 |
| E5a | fair tuning | 1, 4, 8 tilings × 3 α, and the grid × 3 α | 3 | 36 |
| E5b | H-B, tiles | best α of each | 10 | 40 |
| E6 | do A and B add up? | grid or tiles × shaping off or on | 10 | 40 (20 reused) |
| E7 | SARSA (optional) | 2 algorithms × ε = 0.01, 0.1 | 10 | 40 |

**Rule 4.** E5a makes the comparison fair: both representations get the same tuning effort.

**Limit of E2.** With 3 seeds you get a trend, not a claim. Say so, or use more seeds.

## 8. Hypotheses and rejection rules

| ID | Hypothesis | Rejected if |
|---|---|---|
| H0 | α = 0.05 leads at 50,000 episodes; the gap shrinks or reverses at 200,000 | the gap is as large at 200,000 |
| H1 | the score peaks at some N\* | it improves up to 24, or no difference passes the test |
| H2 | γ = 0.55 scores at least 15 points below γ = 0.99 at 50,000 episodes | the test fails, or the gap is smaller (a pilot on 17 Dec already showed that γ = 0.55 still reaches the flag at this budget: see `PROGRESS.md`) |
| H-A | shaping needs fewer episodes to the threshold, final score not worse | no c passes the test, or the final score drops |
| H-B | 8 tilings need fewer episodes than the 12 × 12 grid | the test fails |
| H-AB | shaping + tiles is the best of the four | another cell is as good |

**Rule 5.** Write them in `notes.md`, with the date, before you run.

## 9. Figures

| ID | Shows |
|---|---|
| F1, F2 | training and greedy curves of Table II |
| F3 | your scores next to the paper's |
| F4 | score against number of bins |
| F5, F6 | shaping; tile coding |
| F7 | 2 × 2 interaction |
| F8, F9 | map of actions; map of values |
| F10 | visits per cell |
| F11 | one trajectory in the (position, velocity) plane |

# Part IV. Toward robotics

| Step | Goal | Tools |
|---|---|---|
| R1 | continuous actions | MountainCarContinuous-v0 + SAC or TD3 |
| R2 | a robot-like swing-up | Pendulum, then MuJoCo |
| R3 | robot software | ROS 2 robot wrapped as a Gymnasium environment |
| R4 | embedded | policy table on an ESP32 or STM32 |

ROS 2 support dates (endoflife.date, 17 Dec 2026): Humble until May 2027, Jazzy until May 2029, Lyrical until May 2031.

Why tables stop here: 12 bins on 12 joint variables are 12¹² ≈ 8.9 × 10¹² cells. Continue with [10](../3-beyond-tables/10-beyond-tables.md) and [14](../3-beyond-tables/14-sim-to-real.md).

**Next:** [09d — Reward shaping](09d-reward-shaping.md) · [project hub](README.md)
