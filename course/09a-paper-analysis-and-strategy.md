# MountainCar Q-learning: course and paper analysis, proposed strategy

*Written 13 Dec 2026. Snapshot of the Claude Docs version of the same name.* Phase 1 of the research mission. Nothing here is implemented yet. **Decision (13 Dec): improvements A (reward shaping) and B (tile coding) approved.** The follow-ups are [02-theory-for-the-project.md](09b-theory-for-the-project.md) and [03-architecture-roadmap-evaluation.md](09c-architecture-roadmap-evaluation.md).

## 0. Answer first

- **The paper is weak but useful.** Its method (12 x 12 grid + Q-learning + ε-greedy) is a standard textbook method, not a "novel algorithm". Its experiments cannot be reproduced exactly: the decay, episode budget, score definition and seeds are never given, and several statements are wrong. That is good news for you: a rigorous reproduction is already a contribution, and the critique gives you a strong "État de l'art" and "Discussion".
- **Recommended project shape:** (1) mandatory baseline = tabular Q-learning, Table II reproduced under a defined, multi-seed protocol with greedy evaluation; (2) improvement A = **potential-based reward shaping** using the car's mechanical energy (the paper's own idea, which it never defines, made rigorous); (3) improvement B = **tile coding** with the same Q-learning target (the textbook answer to the paper's core choice, discretization).
- **On "random vs Q-learning vs SARSA":** I disagree with making this the headline comparison. Random is a baseline, not a method. SARSA vs Q-learning is a fine *secondary* check of the paper's Table III, but with ε = 0.01 the two algorithms differ in very few updates, so the most likely outcome is "no measurable difference". That is a valid result, but it does not demonstrate an improvement.
- **Time:** you said you want to finish today. The baseline plus improvement A fits in a long day. Tile coding realistically adds another half-day to a day. Decide in section 7.

## 1. Course analysis (rl-lab/course)

### 1.1 What the course already gives you

| Need for the project | Where | Status |
| --- | --- | --- |
| MDP, return, Bellman optimality | 01 | Covered |
| Q-learning update, terminated vs truncated, optimistic init, ε-greedy with random ties | 04 | Covered, well |
| SARSA, Expected SARSA, on/off-policy, Robbins-Monro, Watkins-Dayan conditions | 05 | Covered |
| Evaluation rules: greedy eval, seeds, baseline, one knob at a time, standard error | 06 | Covered for success rates only |
| Discretization, aliasing, curse of dimensionality, tile coding (concept) | 08 | Covered conceptually |
| Project missions, convergence-violation table, hypothesis format | 09 | Covered |
| DQN, PPO/SAC, sim-to-real | 11-14 | Future extension |

### 1.2 Gaps you need to fill (not in the course)

1. **Potential-based reward shaping** (Ng, Harada and Russell, 1999). Not covered anywhere. Needed for improvement A. Core result to master: adding F(s,s') = γΦ(s') − Φ(s) to the reward does not change the optimal policy.
2. **Tile coding in practice.** 08 explains the idea but not the implementation details you will be asked about: offsets per tiling, index computation, step size α/n_tilings, memory size. Source: Sutton & Barto, §9.5.4 and Example 10.1 (Mountain Car, semi-gradient Sarsa, 8 tilings).
3. **Statistics for comparing two methods.** 06 gives the standard error of a success rate. You also need: mean ± 95% confidence interval across seeds for returns, a significance test for two configs (Welch's t-test or Mann-Whitney U), and why few seeds mislead (Henderson et al., 2018; Agarwal et al., 2021).
4. **Time limits.** 04 states the terminated/truncated rule; the reference for defending it is Pardo et al. (2018), *Time Limits in Reinforcement Learning*.
5. **MountainCar-specific metric facts** (see 6.4): return = −episode length exactly, and the official "solved" definition.

### 1.3 Corrections the course needs (I have not edited any file)

- 09 §1.2, row 2, says the paper "probably uses a constant α (check)". The paper's §IV.B says α should be decreased with a "decay factor". So: the paper intends a decaying α, but gives no formula.
- 08 marks Sutton & Barto Example 10.1 as "unverified". Search results for the book list Example 10.1 as Mountain Car with semi-gradient Sarsa and tile coding; check the exact wording in the PDF before quoting.
- 06 should add: in MountainCar-v0, return and episode length are the same quantity (return = −steps), so they are one metric, not two.

## 2. Reference paper breakdown

Chavali, Kandavalli, T M and Amudha, *Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization*, IEEE MysuruCon 2022, DOI 10.1109/MysuruCon55714.2022.9972352. Full settings table and Table II are already in `projects/01-mountaincar-qlearning/notes.md`; this section is the critical reading.

### 2.1 What it claims

- A "novel algorithm": Q-learning on a 12 x 12 uniform grid of (position, velocity), 3 actions, 144 states.
- Best score −108 (baseline: α 0.008, decay 100, ε 0.01, γ 0.99), close to the −110 reward threshold.
- One-factor-at-a-time tuning of α, γ, ε and "decay" (Table II).
- Tabular Q-learning is "memory and time efficient" compared with SARSA and online Q-learning (abstract, Table III).

### 2.2 Problems, from most to least serious (each checked against the PDF text)

| # | Issue | Where | Why it matters |
| --- | --- | --- | --- |
| 1 | "Decay", episode count, score definition, Q init, seeds, ε schedule, terminal handling: none defined | §IV-V | Table II cannot be reproduced exactly; you must make and justify these choices |
| 2 | Two incompatible discretizations: rounding (pos to 0.1, vel to 0.01, x10, x100) vs N = 12 | §IV.A vs §IV.B | The rounding scheme gives about 19 x 15 cells, not 12 x 12 |
| 3 | Eq. (1) is the Bellman expectation equation for v(s); the actual Q-learning update (with α and the TD error) is never written | §IV.C | The core algorithm is not formally stated |
| 4 | "Q-table... values for probabilities" | §IV.A | Wrong: Q-values are expected returns, not probabilities |
| 5 | Start position "0.521"; "episode ends when the car reaches the top" | §IV.B, §IV.A | Gymnasium: start uniform in [−0.6, −0.4], velocity 0; goal at position ≥ 0.5; episodes also truncate at 200 steps (Gymnasium docs, and `max_episode_steps=200` in the registration) |
| 6 | Energy-based reward described but never defined or tested | §III, §IV.B | We cannot tell whether results use shaped or original rewards. This is the opening for improvement A |
| 7 | Text says best score comes with the lowest decay and ε; Table II's best (−108) has decay 100, and −108 vs −109 from one unrepeated run is noise | §V, Table II | Conclusion is not supported by the table |
| 8 | "Close to threshold": Gym defines solving as an **average of −110 over 100 consecutive trials** (Gym wiki leaderboard). The paper never says its −108 is such an average | Abstract, §V | Figures 3-7 plot averages around −135 to −185, so −108 is probably a best or single value |
| 9 | Table III is qualitative only, no numbers; rates its own method's memory efficiency "Low" while the abstract says "memory efficient"; rates "Q-Learning" validation "Poor" though the method is Q-learning | Table III | The SARSA comparison claim has no evidence |
| 10 | Training times range from 1 h 42 to 8 h 46 for configs differing in one knob | Table II | Suggests different episode budgets or early stopping, undocumented |
| 11 | Future work: "Temporal Difference – 3 (TD3)"; TD3 is Twin Delayed DDPG (Fujimoto et al., 2018), a continuous-action method that does not apply to MountainCar-v0's 3 discrete actions. Ref [17], cited for PPO, is a cleaning-robot paper | §VI | Shows weak grasp of related work |
| 12 | Literature review is mostly unrelated (Viterbi, eye gaze, several self-citations); the standard Mountain Car references (Moore 1990; Sutton 1996; Sutton & Barto) are absent | §II | You must build the real state of the art yourself (section 3) |

### 2.3 What is still useful

- The method is simple, fast and explainable: a 12 x 12 x 3 table is 432 numbers.
- The paper correctly identifies the knobs that matter (α, γ, ε, decay) and γ = 0.55 failing (−200) is consistent with theory: the flag is often 100+ steps away, and 0.55^100 is about 10^-26.
- The "energy" intuition is physically right and leads to a principled improvement.

### 2.4 Your own runs so far (from notes.md and memory, seed 42, Claude's 9 Dec code)

These are the only numbers that exist so far. One seed each, so treat them as indications.

| Config | Episodes | Mean of last 100 training episodes |
| --- | --- | --- |
| Paper baseline | 500 | −200.0 |
| Paper baseline | 5,000 | −162.4 |
| Paper baseline | 20,000 | about −165 |
| α = 0.05 | 20,000 | about −140 |

Reading: at a fixed budget of 20k episodes, α = 0.05 beats α = 0.008, the opposite of Table II. The most likely reason is the episode budget (the paper's Fig. 3 axis suggests about 500k episodes). This is a hypothesis to test, not a finding yet.

## 3. Related work and existing implementations

| Work | What it does | Relevance |
| --- | --- | --- |
| Moore (1990), PhD thesis, Cambridge | Origin of the Mountain Car task | Cite as the problem's origin |
| Sutton (1996), NeurIPS 8, *Generalization in RL: successful examples using sparse coarse coding* | Sarsa(λ) with tile coding (CMACs) on Mountain Car | The classic "better representation" result |
| Sutton & Barto (2018), *RL: An Introduction*, 2nd ed., §6.5, §9.5.4, Ex. 10.1 | Q-learning, tile coding, Mountain Car with 8 tilings | Main textbook reference |
| Watkins & Dayan (1992), *Machine Learning* 8 | Q-learning convergence proof | Theory section |
| Even-Dar & Mansour (2003), *JMLR* 5, *Learning Rates for Q-learning* | Convergence rates of linear vs polynomial step sizes 1/n^ω | Principled meaning for a decaying α |
| Ng, Harada & Russell (1999), ICML, *Policy invariance under reward transformations* | Potential-based reward shaping | Improvement A |
| Pardo et al. (2018), ICML, *Time Limits in RL* | Bootstrapping on time-out | Justifies your truncated handling |
| Henderson et al. (2018), AAAI, *Deep RL that Matters* | Seeds and reporting | Protocol |
| Agarwal et al. (2021), NeurIPS, *Deep RL at the Edge of the Statistical Precipice* | Confidence intervals, IQM, few-run evaluation | Protocol |
| Sinclair, Banerjee & Yu (2019), arXiv 1910.08151, *Adaptive Discretization for Episodic RL in Metric Spaces* | Grid refined where data is dense | Optional / future: adaptive discretization |
| Belamfedel Alaoui & Saoud (2024), arXiv 2406.01548 | Discretization via symbolic abstractions with bounds on Q | Related work on "how to discretize" (preprint) |
| Unzueta (2022), Towards Data Science, *RL applied to the Mountain Car problem* | Tabular (200 x 200 bins) vs RBF Q-learning / SARSA | Blog, not peer-reviewed: a point of comparison for implementations only |
| Varma (2022), MSc thesis, Univ. of Groningen | Binned inputs for Tsetlin machines; 0% wins on MountainCar | Shows binning choices can make MountainCar fail entirely |

I checked titles, authors and venues online for the entries with links in section 8. Moore 1990, Sutton 1996, Watkins & Dayan 1992 and Henderson 2018 are standard references I did not re-open today: check page numbers before final citation.

## 4. Comparative study

Cost = extra effort for you, relative to the existing baseline. Effects are what theory and the literature predict, not measured here.

### 4.1 State representation

| Option | Advantages | Limits | Cost |
| --- | --- | --- | --- |
| Uniform grid, 12 x 12 (paper) | Simple, tiny table, explainable | Aliasing, no generalization, breaks Markov property | Done |
| Uniform grid, swept N (6-40) | Tests the coarse/fine trade-off (08 §1.3) | Finer grids need many more episodes | Low (one knob) |
| Non-uniform bins (denser near v = 0, or fitted to visited region) | Spends cells where the car actually is | One more design choice to justify | Low-medium |
| Tile coding (several shifted grids) | Generalization plus fine resolution, textbook-proven on this task | No longer a pure table (linear function approximation); tabular convergence guarantee no longer applies | Medium |
| Adaptive discretization | Theory-backed refinement | Much more complex | High: future work only |

### 4.2 Exploration

| Option | Advantages | Limits | Cost |
| --- | --- | --- | --- |
| Constant ε = 0.01 + zero init (current) | Zero init is optimistic here (rewards all −1), so it drives most exploration | ε then barely matters; hard to attribute effects | Done |
| Decaying ε (1.0 → 0.01) | Standard; easy to explain | With optimistic init it may add little | Low |
| Pessimistic init ablation (e.g. Q = −100) | Shows experimentally why zero init matters | Expect it to do worse | Very low |
| Count-based bonus / UCB | Principled directed exploration | Needs visit counts, adds a knob | Medium |

### 4.3 Reward shaping

| Option | Advantages | Limits | Cost |
| --- | --- | --- | --- |
| None (Gym reward −1 per step) | Faithful | Sparse: no signal until the first success | Done |
| Ad-hoc bonus (e.g. reward for height) | Often speeds learning | Can change the optimal policy; agent can farm the bonus | Low, but hard to defend |
| Potential-based shaping with mechanical energy | Optimal policy provably unchanged (Ng et al., 1999); matches the paper's own idea | Needs a scale factor; benefit is faster learning, not a better optimum | Low |

### 4.4 Hyperparameter optimization

| Option | Advantages | Limits | Cost |
| --- | --- | --- | --- |
| One factor at a time (paper) | Easy to read | Misses interactions; one baseline only | Low |
| Small grid (e.g. α x ε) with seeds | Shows interactions, e.g. α x episode budget | Compute grows multiplicatively | Medium |
| Random search / Optuna | Efficient for many knobs | Overkill for 4 knobs; adds a library | Not recommended |
| Visit-count α schedule α = 1/(1+n(s,a))^ω | Meets Robbins-Monro for 0.5 < ω ≤ 1 (Even-Dar & Mansour); gives "decay" a precise meaning | Your own interpretation, not the paper's | Low |

### 4.5 Convergence and stability

| Option | Advantages | Limits |
| --- | --- | --- |
| Training curve only (paper) | Cheap | Mixes exploration noise with learning |
| Periodic greedy evaluation on fixed seeds | Measures the learned policy itself | Costs extra episodes (small) |
| Multi-seed mean ± 95% CI, episodes-to-threshold | Lets you claim "better" with evidence | Needs 10+ seeds for tight intervals |
| Double Q-learning (van Hasselt, 2010) | Reduces maximization bias | MountainCar is deterministic given the start, so the bias is small: low priority |

## 5. Mandatory vs optional

**Mandatory (from the assignment):** tabular Q-learning on MountainCar-v0; explain discretization; analyse learning: cumulative reward, number of episodes, convergence, learning curves; justify hyperparameters; reproducible experiments; the 9 report sections.

**Optional:** everything in section 4 beyond the baseline, SARSA comparison, robotics extension.

## 6. Proposed strategy (for your approval)

### 6.1 Stage 1: rigorous baseline (mandatory)

- Your own implementation (you write it). Fix and document the paper's gaps: uniform 12 x 12 grid with clip; zero init; random tie-break; bootstrap on truncated only; your definition of "decay".
- Reproduce Table II's 5 configs at a **fixed, stated budget** (proposal: 50,000 episodes; about 6 min per run at the measured ~140 episodes/s per core, so 5 configs x 10 seeds is about 5 h on one core, about 1.5 h on 4 cores. Estimate; time it on your machine).
- Plus a random agent row as the floor, and one long baseline run (e.g. 200k episodes) to test the "budget" explanation.
- Report "your score vs the paper's score" with your score definition stated.

### 6.2 Stage 2: improvement A, potential-based reward shaping (recommended)

- Potential from the environment's own dynamics. Velocity update: v' = v + (a−1)·0.001 − 0.0025·cos(3x). The term −0.0025·cos(3x) is −dU/dx for U(x) = (0.0025/3)·sin(3x). So mechanical energy E(x,v) = ½v² + (0.0025/3)·sin(3x), and Φ(s) = k·E(s).
- Shaped reward used for learning only: r' = r + γΦ(s') − Φ(s), with Φ = 0 at the goal (terminated). **All reported scores use the original −1 per step reward.**
- Hypothesis H-A (written before running): "With shaping, the number of episodes to reach a greedy-evaluation mean of −110 (or a fixed level such as −130) drops by a meaningful amount, and the final greedy return is not worse." Rejection: the CIs overlap at every k tested.
- k is a new knob: test 2-3 values so the result is not one lucky scale. You will derive k so the shaping term is comparable to −1 per step; I'll walk you through that in phase 2.

### 6.3 Stage 3: improvement B, tile coding (recommended if time allows)

- Same Q-learning target and ε-greedy; only the representation changes: e.g. 8 tilings of 8 x 8 tiles (Sutton & Barto setup), step size α/8.
- Compare at **equal episode budget** and report memory (8 x 8 x 8 x 3 = 1,536 weights vs 432 for the 12 x 12 table).
- Hypothesis H-B: "Tile coding reaches the target level in fewer episodes and with lower variance across seeds than the 12 x 12 grid."
- Report it honestly as linear function approximation, a comparison against the mandatory tabular baseline, not a replacement.

### 6.4 Metrics and protocol (summary; full plan in phase 2)

- **Cumulative reward per episode** (training), moving average 100, mean ± 95% CI over 10 seeds.
- **Greedy evaluation** every N episodes: ε = 0, no updates, 100 episodes on a fixed set of evaluation seeds disjoint from training seeds.
- **Success rate** = share of evaluation episodes that terminate (reach x ≥ 0.5) before 200 steps.
- **Episode length**: report it, but state that length = −return in this environment, so it is the same information.
- **Convergence**: episodes until the greedy evaluation mean first reaches −110 (Gym's "solved" level) and stays there for the next 3 evaluations; area under the evaluation curve; spread across seeds in the last 10% of training.
- **Comparisons**: Welch's t-test (or Mann-Whitney U) on final greedy scores across seeds, plus CIs. No claim of improvement without non-overlapping CIs or p < 0.05.
- **Reproducibility**: config file per run, seeds logged, one CSV per run, versions of Python/gymnasium/numpy recorded.

### 6.5 Where SARSA fits

Optional, after A. One-line change to the target; frame it as "testing the paper's Table III claim", not as an improvement. Predict before running: near-identical results at ε = 0.01, differences only if ε is larger.

### 6.6 Robotics extension (preview; full proposal in phase 2)

- Tables do not scale: 12 bins over 12 joint dimensions is about 9·10^12 cells. The path is function approximation → DQN → PPO/SAC (course 10-13), first on MountainCarContinuous-v0.
- Simulation: wrap a ROS 2 robot as a Gymnasium environment; Unity via the Unity Robotics Hub (ROS-TCP-Connector) or Unity ML-Agents (Juliani et al., 2018); Gazebo via gym-gazebo2 (Lopez et al., 2019, check if still maintained).
- An IoT angle that fits your degree: the final 12 x 12 x 3 policy is 432 values (1.7 KB as float32, or 144 bytes as a greedy action table) and can run on a microcontroller. That is a credible embedded demo; full robotics is not needed for the grade.

## 7. Decisions for you

1. Improvements: A + B (recommended), A only (fastest), or B only.
2. Episode budget per run (proposal: 50k) and seeds (proposal: 10).
3. Your definition of "decay": decaying α by episode, as in plan_completion.md (in the project files copy, not in your local repo), or the visit-count schedule of 4.4.
4. Whether "finish today" means the code and experiments, or also the report (the report alone needs several days to be good).

## 8. References (verified online today unless marked)

- Chavali S.T., Kandavalli C.T., T M S., Amudha J. (2022). IEEE MysuruCon. https://doi.org/10.1109/mysurucon55714.2022.9972352
- Gymnasium, MountainCar-v0 documentation. https://gymnasium.farama.org/environments/classic_control/mountain_car/ ; registration (`max_episode_steps=200`, `reward_threshold=-110.0`): https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/__init__.py
- OpenAI Gym wiki, Leaderboard ("solving" = average −110 over 100 consecutive trials). https://github.com/openai/gym/wiki/Leaderboard
- Sutton R.S., Barto A.G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. http://incompleteideas.net/book/the-book-2nd.html
- Ng A.Y., Harada D., Russell S. (1999). Policy invariance under reward transformations. ICML. https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html
- Even-Dar E., Mansour Y. (2003). Learning Rates for Q-learning. JMLR 5. https://jmlr.org/papers/v5/evendar03a.html
- Pardo F., Tavakoli A., Levdik V., Kormushev P. (2018). Time Limits in Reinforcement Learning. ICML. https://proceedings.mlr.press/v80/pardo18a.html
- Agarwal R. et al. (2021). Deep RL at the Edge of the Statistical Precipice. NeurIPS. https://arxiv.org/abs/2108.13264
- Sinclair S., Banerjee S., Yu C.L. (2019). Adaptive Discretization for Episodic RL in Metric Spaces. https://arxiv.org/abs/1910.08151
- Belamfedel Alaoui S., Saoud A. (2024). How to discretize continuous state-action spaces in Q-learning: a symbolic control approach. arXiv preprint. https://arxiv.org/abs/2406.01548
- Unzueta D. (2022). Reinforcement learning applied to the Mountain Car problem. Towards Data Science (blog). https://towardsdatascience.com/reinforcement-learning-applied-to-the-mountain-car-problem-1c4fb16729ba/
- Varma V.R. (2022). Interpretable RL with the Regression Tsetlin Machine. MSc thesis, Univ. of Groningen. https://fse.studenttheses.ub.rug.nl/26483/
- Juliani A. et al. (2018). Unity: A General Platform for Intelligent Agents. https://arxiv.org/abs/1809.02627
- Lopez N.G. et al. (2019). gym-gazebo2, a toolkit for RL using ROS 2 and Gazebo. https://arxiv.org/abs/1903.06278
- Unity Robotics Hub. https://github.com/Unity-Technologies/Unity-Robotics-Hub
- Not re-opened today (standard references, check details before citing): Moore A. (1990), PhD thesis, Univ. of Cambridge; Sutton R.S. (1996), NeurIPS 8; Watkins C., Dayan P. (1992), Machine Learning 8:279-292; Henderson P. et al. (2018), AAAI; van Hasselt H. (2010), Double Q-learning, NeurIPS; Fujimoto S. et al. (2018), TD3, ICML.

**Next:** [09b — Theory for the project](09b-theory-for-the-project.md) · [project hub](README.md#mountaincar-project-hub)
