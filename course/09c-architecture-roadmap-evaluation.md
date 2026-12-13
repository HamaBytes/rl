# MountainCar Q-learning: architecture, roadmap, evaluation plan, robotics extension

*Written 13 Dec 2026. Snapshot of the Claude Docs version of the same name.* Deliverables 6, 7 and 8. No code: every module is described in words, and you write all of it. Scope: tabular Q-learning baseline (mandatory) + improvement A (potential-based reward shaping) + improvement B (tile coding). Theory is in [02-theory-for-the-project.md](09b-theory-for-the-project.md); the paper analysis is in [01-paper-analysis-and-strategy.md](09a-paper-analysis-and-strategy.md).

## Part I. Architecture

### 1. Design principles

1. **One update rule, swappable parts.** The agent's learning code must not know whether it uses a grid or tile coding, or whether the reward is shaped. Then any difference in results comes from the part you changed, not from a second implementation. This is your strongest argument for a fair comparison.
2. **Everything a run depends on lives in its config**, and is saved next to its results.
3. **Results are data, figures are derived.** Training writes CSV files; analysis reads them. Never compute a reported number inside the training script.
4. **Seeds are explicit**, both for the agent's randomness and the environment.
5. **Leave existing files alone.** Claude's q_learning.py from 9 Dec stays as a reference; you write your version in new files and only compare at the end.

### 2. Proposed folder layout (inside projects/01-mountaincar-qlearning/)

| Path | Contents |
| --- | --- |
| `mc/config` | The list of all knobs with their defaults (paper baseline), and reading/saving a config file |
| `mc/representation` | Two interchangeable state representations: the uniform grid and the tile coder |
| `mc/shaping` | The energy function E(x,v), the potential Φ, and the shaped-reward rule (including the terminated case) |
| `mc/schedules` | ε schedule and α schedule (your definition of the paper's "decay") |
| `mc/agent` | Value lookup, ε-greedy action choice with random tie-break, the Q-learning update; optional SARSA switch |
| `mc/train` | One training run: config + seed in, per-episode log + periodic evaluation log out |
| `mc/evaluate` | Greedy evaluation on a fixed list of start seeds, no learning |
| `experiments/configs/` | One small JSON file per experiment (JSON avoids adding a dependency) |
| `experiments/run` | Runs a config for a list of seeds, in parallel processes (standard library), skips runs whose CSV already exists |
| `analysis/` | Aggregation across seeds, confidence intervals, tests, figures |
| `tests/` | The unit tests listed in section 4 |
| `results/raw/<experiment>/` | One training CSV and one evaluation CSV per (config, seed), plus the config copy |
| `results/summary/` | Tables and figures used in the report |
| `README.md` | How to reproduce every figure with one command each |

### 3. Module responsibilities (interfaces in words)

**Representation.** Two operations, the same for both kinds: "given an observation, return the list of active feature indices" and "how many features exist". The grid returns exactly one index (the cell). The tile coder returns one index per tiling. The value of action a is the sum of the weights at the active indices, and the update spreads (α / number of active indices) · δ over them. With one tiling, this is exactly the table. That shared interface is what makes the comparison fair.

**Shaping.** Given (s, s', terminated, γ), return the extra reward γΦ(s') − Φ(s), with Φ(s') = 0 when terminated. It is applied only inside the learning update. The log stores the original reward.

**Schedules.** Given the episode number (and, for a per-visit α, the visit count), return ε or α. Constant is a special case.

**Agent.** Holds the weight array (features × 3 actions), chooses actions, applies the update with the terminated/truncated rule.

**Train.** Builds the environment, seeds it once, loops over episodes, and every K episodes calls the evaluator on a copy of the current weights. Writes per-episode: episode, original return, steps, reached goal, ε, α. Writes per-evaluation: episode, mean return, std, success rate.

**Evaluate.** Uses its own environment instance, the fixed evaluation seeds, ε = 0, and never updates weights.

**Analysis.** Loads all CSVs of an experiment, aligns them by episode, computes mean and 95% bootstrap confidence interval across seeds, runs the comparison tests, draws the figures.

### 4. Tests you should write first (each states what "correct" means)

| Test | Passes when |
| --- | --- |
| Grid edges | lowest corner gives the first cell, highest corner gives the last cell, a hand-computed middle point gives the expected cell |
| Tile coder count | every observation activates exactly n indices, all within range |
| Tile coder reduces to grid | with 1 tiling and no offset, it returns the same cell as the grid for many random observations |
| Neighbouring states share tiles | two very close observations share most active tiles with 8 tilings |
| Shaping telescopes | with γ = 1, the sum of shaping terms over a recorded trajectory equals Φ(last) − Φ(first) |
| Shaping at the flag | when terminated, the extra reward is −Φ(s) |
| Q-values stay in range | after a short training run with the original reward, all visited values lie in [−100, 0] |
| Greedy tie-break | with an all-zero row, each action is picked about one third of the time over a few thousand draws |
| Reproducibility | same config + same seed gives byte-identical CSVs |
| Evaluation does not learn | weights are identical before and after an evaluation call |

## Part II. Roadmap

Times are my estimates for you writing the code yourself. Treat them as rough.

| Stage | Work | Done when | Estimate |
| --- | --- | --- | --- |
| 0 | Environment: `uv sync` in rl-lab (gymnasium 1.4.0 is locked in uv.lock); record Python, numpy, gymnasium versions in notes.md | `import gymnasium` works, versions noted | 15 min |
| 1 | Grid representation, agent, ε-greedy, train loop, CSV log, first 5 tests | Reproducibility test passes; 5k episodes of the paper baseline rise clearly above −200 | 2-3 h |
| 2 | Greedy evaluator + periodic evaluation in training | Evaluation tests pass | 45 min |
| 3 | Experiment runner + configs; launch Table II reproduction (E1) and random baseline (E0) | 50 runs finished | 45 min + compute |
| 4 | Analysis: aggregation, bootstrap CI, figures F1-F3 | Table "yours vs paper" exists | 1.5 h |
| 5 | Shaping module + its 2 tests; launch E4 | Tests pass, 30 runs finished | 1 h + compute |
| 6 | Tile coder + its 3 tests; launch E5, then E6 | Tests pass, runs finished | 2-3 h + compute |
| 7 | Hypothesis runs E2, E3; optional SARSA E7 | Runs finished | 30 min + compute |
| 8 | All figures, statistics table, notes for the discussion | Every report number traces to a CSV | 2 h |

**Today (realistic):** stages 0-5, so the baseline and shaping. Stage 6 (tile coding) tomorrow. Launch long computations before working on the next stage, so the machine works while you code.

**If you fall behind, keep this order:** E1 (Table II), E4 (shaping), E5 (tile coding), E3 (bins), E2 (budget), E6, E7.

## Part III. Experimental evaluation plan

### 5. Fixed protocol (same for every experiment)

| Item | Setting | Why |
| --- | --- | --- |
| Environment | MountainCar-v0, gymnasium 1.4.0, 200-step limit | As specified; version recorded |
| Training seeds | 0-9 (10 seeds) | Enough for useful confidence intervals at low cost |
| Evaluation start states | seeds 10,000-10,099, the same 100 for every method and every evaluation | Every method faces identical start states, which removes start-state luck from comparisons |
| Budget | 50,000 episodes per run (default; you may change it) | Fixed budget makes methods comparable; stated in the report |
| Evaluation frequency | every 1,000 episodes, 100 greedy episodes | 50 points per curve, about 10% extra episodes |
| Reported reward | original −1 per step, always | Shaped reward is only a learning signal |
| Analysis rule | hypotheses and their rejection criteria written in notes.md **before** running | Prevents fitting the story to the results |

**Compute.** Measured on 13 Dec: about 140 episodes per second per core with the grid. 50k episodes is then about 6 min per run; 50 runs about 5 h on one core, about 1.5 h on 4. Tile coding will be slower; time one run before planning.

### 6. Metrics (exact definitions)

| Metric | Definition |
| --- | --- |
| Training return curve | original return per episode, moving average over 100 episodes; mean and 95% CI across seeds |
| Greedy evaluation curve | mean return over the 100 evaluation episodes at each evaluation point; mean and 95% CI across seeds |
| Final score (**primary metric**) | mean of the last 5 evaluation points of a run (500 greedy episodes), then averaged across seeds |
| Success rate | share of evaluation episodes that reach the flag (terminated) |
| Episode length | = −return here; reported once, not counted as a separate result |
| Episodes to threshold (**second primary metric**) | first evaluation point where the greedy mean ≥ −110 and stays ≥ −110 for the next 2 points; runs that never get there are recorded as "not reached" and counted, never dropped |
| Area under the evaluation curve | mean of all evaluation points: summarizes learning speed in one number |
| Stability | standard deviation across seeds of the final score |
| Comparison with the paper | Gym's definition: average over 100 consecutive greedy episodes (our evaluation block) |

### 7. Statistics

- **Confidence intervals:** 95% percentile bootstrap across the 10 seeds (10,000 resamples). Computable with numpy alone.
- **Comparing two configs:** permutation test on the difference of mean final scores (numpy alone), plus the effect size in return units. Welch's t-test is the usual alternative but needs scipy, which is not in your pyproject.
- **Many comparisons:** apply the Holm correction within each experiment.
- **Decision rule:** call something an improvement only if the corrected p < 0.05 **and** the difference is practically meaningful (decide the threshold before running, e.g. 5 return points, or 10% fewer episodes to threshold).
- **Censored runs** (threshold never reached): report how many, and compare "episodes to threshold" only with a method that handles them (for example, count them at the budget and say so).

### 8. Experiments

| ID | Question | Configs | Seeds | Runs |
| --- | --- | --- | --- | --- |
| E0 | Floor: what does random get? | random policy, evaluation only | 10 | 10 short |
| E1 | Table II under a defined protocol | the paper's 5 configs | 10 | 50 |
| E2 | Budget hypothesis H0: does α = 0.008 overtake α = 0.05 with more episodes? | those 2 configs at 200k episodes | 3 | 6 long |
| E3 | H1: resolution sweet spot | bins 6, 9, 12, 18, 24 at the best E1 config | 10 | 50 |
| E4 | H-A: shaping speeds learning | best E1 config + shaping at c = 3 values; no-shaping control comes from E1 | 10 | 30 |
| E5a | Fair tuning for tile coding | tilings 1, 4, 8 × α 3 values; **same α sweep for the 12 × 12 grid** | 3 | 36 |
| E5b | H-B: tile coding vs grid | best α of each from E5a | 10 | 40 |
| E6 | Do the two improvements add up? | 2 × 2: grid/tiles × shaping off/on, best settings | 10 | 40 (20 reused) |
| E7 (optional) | Paper's Table III: SARSA vs Q-learning | best grid config, ε = 0.01 and ε = 0.1 | 10 | 40 |

Why E5a matters: tile coding divides α by the number of tilings, so the paper's α would make it learn far too slowly. Giving both methods the same tuning budget is what makes the comparison fair. Say it in the report.

### 9. Hypotheses (write them in notes.md before running)

| ID | Hypothesis | Rejected if |
| --- | --- | --- |
| H0 | At 50k episodes α = 0.05 beats α = 0.008; at 200k the gap shrinks or reverses | the gap at 200k is as large as at 50k |
| H1 | Final score rises with bins up to some N*, then falls, at a 50k budget | scores increase monotonically up to 24, or differences are within the CIs |
| H2 | γ = 0.55 never reaches the goal in evaluation (theory: horizon about 2 steps) | any seed reaches a success rate above 0 |
| H-A | Shaping reduces episodes to threshold without lowering the final score | the CIs overlap for every c, or the final score drops |
| H-B | 8 tilings reach the threshold in fewer episodes with lower spread across seeds than the 12 × 12 grid, at equal budget | CIs overlap, or spread is not lower |
| H-AB | The 2 improvements combine (the best of E6 is shaping + tiles) | the combination is not better than the best single improvement |

### 10. Figures

| Figure | Shows | Used in report section |
| --- | --- | --- |
| F1 | Training curves for the 5 Table II configs, mean + CI band | Résultats |
| F2 | Greedy evaluation curves for the same | Résultats |
| F3 | Your final scores vs the paper's scores, one point per config with CI | Résultats / discussion |
| F4 | Final score vs number of bins (E3) | H1 |
| F5 | Evaluation curves, shaping c values vs no shaping (E4) | Improvement A |
| F6 | Evaluation curves, grid vs 1/4/8 tilings (E5b) | Improvement B |
| F7 | 2 × 2 interaction plot (E6) | Discussion |
| F8 | Greedy action map over (position, velocity), grid vs tile coding | Méthodologie / discussion |
| F9 | Value map max_a Q over (position, velocity) | Discussion |
| F10 | Visit counts per cell after training | Limits: unreachable cells |
| F11 | One greedy trajectory drawn in the (position, velocity) plane: the swing-up spiral | Introduction / environment |

### 11. Reporting rules

- Every number in the report comes from a CSV in results/ through the analysis scripts.
- Report runs that failed or never reached the threshold; never drop a seed.
- Each table says the budget, the number of seeds, and what the ± means (95% CI).
- Your scores and the paper's are compared only with the score definition stated, and you say the paper's is unknown.

## Part IV. Robotics extension proposal (future work, not required)

### 12. Why this project does not transfer directly

- **Tables do not scale:** 12 bins on 12 robot joint variables is about 9·10¹² cells (module 08).
- **Robots use continuous actions** (torques, velocities); MountainCar-v0 has 3 discrete actions.
- **Simulation is not reality:** friction, delays, noise (module 14).

The paper's own future work mentions TD3, which actually belongs here: TD3 (Fujimoto et al., 2018) is a continuous-action method, usable on MountainCarContinuous-v0, not on MountainCar-v0.

### 13. A staged path

| Step | Goal | Tools | What it teaches |
| --- | --- | --- | --- |
| R1 | Same task, continuous actions | MountainCarContinuous-v0 + SAC or TD3 (course 12-13) | Function approximation, continuous control |
| R2 | A physical analogue | Pendulum swing-up or a Furuta pendulum in MuJoCo (course 14 §1.5) | Same "build energy first" problem on a robot-like system |
| R3 | Robot software stack | ROS 2 Jazzy (LTS to May 2029) or Lyrical (LTS to May 2031): wrap a simulated robot as a Gymnasium environment (step = publish command, wait for next state; reset = service call) | Synchronizing a learner with a robot system: simulation time, lockstep, latency |
| R4 | Unity as simulator | Unity Robotics Hub with ROS-TCP-Connector/Endpoint, or ROS2 For Unity (native), or Unity ML-Agents with its gym wrapper | Visualization and a digital twin |
| R5 | Embedded deployment | ESP32 or STM32 running a learned policy | Your IoT strength |

### 14. Honest assessment of the tools

- **For training RL,** MuJoCo with Gymnasium is simpler and faster than Unity + ROS 2. Use Unity + ROS 2 for system integration and visualization, not because it trains better.
- **Unity ML-Agents' `UnityToGymWrapper`** (package mlagents_envs) is documented for the classic gym API, single agent only. The docs don't mention Gymnasium, so expect adapter work.
- **Unity Robotics Hub** connects Unity to ROS over TCP (ROS-TCP-Connector on the Unity side, ROS-TCP-Endpoint as a ROS node). Check its current requirements page before starting: I could not confirm its recent release activity.
- **gym-gazebo2** (Lopez et al., 2019) is the classic ROS 2 + Gazebo RL toolkit, but it dates from 2019 and is probably not maintained. Treat it as related work, not a dependency.

### 15. An IoT demo that fits your degree (idea, feasibility unverified)

The final 12 × 12 greedy policy is 144 action codes, 144 bytes. A small motorized cart on a U-shaped track with an encoder (position) could run that lookup table on a microcontroller. The physics would differ from the simulator (friction, motor limits), which is exactly the sim-to-real gap of module 14. This is a strong talking point for the oral even if you never build it.

## References

See [09a §8](09a-paper-analysis-and-strategy.md) and [09b](09b-theory-for-the-project.md) for the RL references. Tools: gymnasium 1.4.0 (rl-lab/uv.lock) · ROS 2 releases and end-of-life dates (https://endoflife.date/ros-2, https://docs.ros.org/en/lyrical/Releases/Release-Lyrical-Luth.html) · Unity ML-Agents Python Gym API (https://docs.unity3d.com/Packages/com.unity.ml-agents@4.0/manual/Python-Gym-API.html) · Juliani et al. 2018, Unity: A General Platform for Intelligent Agents (https://arxiv.org/abs/1809.02627) · Unity Robotics Hub (https://github.com/Unity-Technologies/Unity-Robotics-Hub) · ROS-TCP-Endpoint (https://github.com/Unity-Technologies/ROS-TCP-Endpoint) · ROS2 For Unity (https://discourse.ros.org/t/ros2-for-unity/22022) · Lopez et al. 2019, gym-gazebo2 (https://arxiv.org/abs/1903.06278) · Fujimoto et al. 2018, TD3, ICML (not re-opened today).

**Next:** [09d — Reward shaping](09d-reward-shaping.md) · [project hub](README.md#mountaincar-project-hub)
