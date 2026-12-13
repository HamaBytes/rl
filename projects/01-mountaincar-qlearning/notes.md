# MountainCar Q-learning notes

## Paper settings (Chavali et al., MysuruCon 2022, DOI 10.1109/MysuruCon55714.2022.9972352)

Source: the PDF, read on 8 Dec 2026. "UNCLEAR" = the paper does not state it.

| Setting | Value in paper | Where |
|---|---|---|
| Env | MountainCar-v0 (OpenAI Gym) | Abstract, §IV.C |
| Position range | [-1.2, 0.6] | §IV.B, §IV.C (§IV.A typo writes "(1.2 – 0.6)") |
| Velocity range | [-0.07, 0.07] | §IV.A, §IV.C |
| Reward threshold ("solved") | -110 | §IV.C |
| Actions | 3 (0, 1, 2) | §IV.A |
| Bins per dimension | N = 12, so 12 x 12 = 144 states ("12 tables with 12 rows and 3 columns") | §IV.B |
| Bin edges / method | UNCLEAR: N = 12 is stated, but §IV.A also describes rounding pos to 0.1 and vel to 0.01 (x10, x100), which would NOT give 12 x 12 | §IV.A vs §IV.B |
| Update rule | Eq. (1): Q(s,a) = r + γ max_a' Q(s',a') (no α, no TD error written) | §IV.C |
| α (learning rate), baseline | 0.008 | §V a), Table II |
| γ (discount), baseline | 0.99 | §V b), Table II |
| ε, baseline | 0.01 | §V d), Table II |
| "Decay" (a), baseline | 100 | §V c), Table II |
| What "decay" decays (α? ε? both?) and its formula | UNCLEAR. §IV.B only says α should decrease via a "decay factor" | §IV.B |
| ε schedule (fixed or decaying, min value) | UNCLEAR | |
| Number of training episodes | UNCLEAR in text. Fig. 3 x-axis ticks run 50,000 to 450,000, so roughly 500k episodes, plotted as averages per 50k (my reading of the figure, not stated) | Fig. 3 |
| How "Score" in Table II is computed | UNCLEAR (best average? last average? greedy test run? over how many episodes?) | Table II |
| Q-table initialisation | UNCLEAR | |
| Reward shaping | UNCLEAR. §III talks about rewarding "energy", but no shaped reward is defined | §III |
| Seeds, number of runs | UNCLEAR (none given) | |
| terminated vs truncated handling | UNCLEAR | |
| Hardware / time | Jupyter, i7, 16 GB RAM, ~1.5 days total | §V |

## Table II (exact)

| α | Decay | ε | γ | Score | Training time | Changed vs baseline |
|---|---|---|---|---|---|---|
| 0.008 | 100 | 0.01 | 0.55 | -200.0 | 2 h 5 min | γ down |
| 0.008 | 100 | 0.1 | 0.99 | -166.0 | 3 h 3 min | ε up |
| 0.05 | 100 | 0.01 | 0.99 | -164.0 | 1 h 59 min | α up |
| 0.008 | 100 | 0.01 | 0.99 | -108.0 | 8 h 46 min | baseline |
| 0.008 | 10 | 0.01 | 0.99 | -109.0 | 1 h 42 min | decay down (row bolded in paper) |

## Points to discuss critically in the report

- The text says the best score comes when ε and decay are lowest, but the table's best (-108) is at decay = 100, not 10 (-109). A 1-point gap with an unknown number of runs is probably noise.
- One-factor-at-a-time tuning around one baseline; no seeds, no repeats, no error bars.
- Paper says the start position is 0.521. In Gymnasium the start position is uniform in [-0.6, -0.4] with velocity 0 (verify in the docs and cite).
- Fig. 3-7 curves sit around -135 to -185, while Table II reports -108, so "Score" is not the plotted average.
- Table III (memory/speed vs SARSA, Q-learning) has no numbers behind it.

## Our implementation choices (gaps in the paper, filled and justified)

| Gap | Our choice | Why |
|---|---|---|
| Bin edges | 12 equal-width bins per dimension over the full ranges, floor then clip to [0, 11] | Matches N = 12; clip handles the upper bound (0.6 or 0.07 would give index 12) |
| Q init | zeros | Rewards are always -1, so true Q < 0: zeros are optimistic and push the agent to try untried actions even with ε = 0.01 |
| Ties in argmax | broken at random | With zeros, `np.argmax` would always pick action 0 |
| terminated | target = r (no bootstrap) | Reaching the flag ends the MDP; no future reward |
| truncated (200 steps) | target = r + γ max Q(s') (bootstrap) | Time limit is not part of the MDP; s' still has a future |
| "Decay" | not mapped yet; ε uses a multiplicative per-episode decay (`--eps-decay`, 1.0 = constant) | The paper never defines it |
| Seeds | env: `reset(seed=seed)` once, then `reset()`; agent: one `np.random.default_rng(seed)` | Same seed gives the same CSV byte for byte (checked) |

## Runs so far (seed 42)

| Config | Episodes | Goal reached | Mean reward, last 100 | Best episode |
|---|---|---|---|---|
| Random agent | 10 | 0 | -200 | -200 |
| Paper baseline (α 0.008, γ 0.99, ε 0.01) | 500 | 0 | -200.0 | -200 |
| Paper baseline | 5,000 | 765 | -162.4 | -118 |
| Sanity check, α 0.1 (not a paper config) | 3,000 | 1,853 | -144.3 | -91 |

Reading: with α = 0.008, 500 episodes is far too few: an update moves Q by under 1% of the error. The code does learn (5k and α 0.1 runs), so the flat -200 at 500 is a budget issue, not a bug. The paper appears to use about 500k episodes (Fig. 3).

## Suivi prep (9 Dec)

- **Done:** reproducible random agent (-200), paper settings extracted with gaps marked UNCLEAR, discretization (12 x 12, hand-checked), Q-learning with ε-greedy and correct terminated/truncated handling, CSV logging; same seed gives identical results.
- **Current problem:** the paper does not define "decay", the number of episodes, or how "Score" is measured, so Table II cannot be reproduced exactly; at the paper's α = 0.008 the agent needs thousands of episodes before it improves.
- **Next steps:** full training runs (several seeds), learning curves (moving average + std band), reproduce the 5 configs of Table II side by side with the paper, then hypotheses H1-H3 and the report.

Questions for Rym Ben Smida:
1. What is the confirmed submission deadline for the code and the report?
2. Is the project done alone or in a group (and if a group, how many people)?
