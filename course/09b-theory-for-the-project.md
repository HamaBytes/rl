# MountainCar Q-learning: theory for the project

*Written 13 Dec 2026. Snapshot of the Claude Docs version of the same name.* Deliverable 2 of the research mission. It connects your course (rl-lab/course, modules 01, 04, 05, 06, 08) to this project, and adds what the course does not cover: reward shaping, tile coding in practice, and statistics for comparing methods. No solution code. Each section ends with a question your examiner could ask you.

## 1. The problem as an MDP (*processus de décision markovien*)

**State** s = (x, v): position x ∈ [−1.2, 0.6], velocity v ∈ [−0.07, 0.07]. Continuous.

**Actions** a ∈ {0 push left, 1 no push, 2 push right}.

**Dynamics** (Gymnasium docs), deterministic once the start state is drawn:

- v' = v + (a − 1)·0.001 − 0.0025·cos(3x), clipped to [−0.07, 0.07]
- x' = x + v', clipped to [−1.2, 0.6]; hitting the left wall sets v' = 0

**Start:** x uniform in [−0.6, −0.4], v = 0. Not 0.521 as the paper says.

**Reward:** −1 every step, including the last one.

**End of episode:** *terminated* when x ≥ 0.5 (the flag); *truncated* after 200 steps (time limit added by the registration, `max_episode_steps=200`).

**Why it is hard:** the engine (0.001) is weaker than gravity on the slope (up to 0.0025), so driving straight right never works. The car must first move away from the goal to build momentum. And the reward is the same (−1) everywhere until the flag: no hint which direction is good. This is a *sparse reward* problem.

> Examiner: "Why can't a greedy hill-climbing controller solve it?" Because the engine is weaker than gravity: the optimal policy first goes away from the goal.

## 2. Policies and values

- **Policy** π(a|s): how the agent picks actions. Greedy policy: π(s) = argmax_a Q(s,a).
- **Return** G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + … (module 01).
- **Action value** Q^π(s,a) = expected return after taking a in s, then following π.
- **Bellman optimality:** Q*(s,a) = E[ r + γ max_a' Q*(s',a') ]. If you know Q*, the greedy policy is optimal.

**What Q-values mean in MountainCar.** Every step costs −1. If the flag is T steps away under the greedy policy, then

Q = −(1 + γ + … + γ^(T−1)) = −(1 − γ^T)/(1 − γ).

With γ = 0.99:

| Steps to goal T | Q |
| --- | --- |
| 1 | −1.0 |
| 50 | −39.5 |
| 100 | −63.4 |
| 150 | −77.9 |
| never (bootstrap forever) | −100 |

So every correct Q-value lies in [−100, 0]. This is a free **sanity check** for your code: a learned value below −100 or above 0 is a bug.

> Examiner: "What does Q = −63 mean for this cell?" The greedy policy needs about 100 more steps from there.

## 3. Q-learning

**Update** (module 04 §1.4):

Q(s,a) ← Q(s,a) + α · [ target − Q(s,a) ], with target = r + γ · max_a' Q(s',a') and δ = target − Q(s,a) the *TD error*.

- **Off-policy:** the target uses max (the greedy policy) while the agent behaves ε-greedily. It learns Q* while exploring. SARSA uses Q(s',a') with the action actually taken, so it learns the value of the exploring policy (module 05).
- **Terminated vs truncated:** if the car reached the flag, there is no future: target = r. If the episode was cut by the 200-step limit, the state still has a future: keep r + γ max Q(s'). Treating a time-out as terminal teaches the agent that some states are worth −1 when they are not (Pardo et al., ICML 2018).
- **The paper's Eq. (1)** is the Bellman equation for v(s), not this update. In your report, write the update above and say the paper omits it.

**Worked example with this project's numbers.** α = 0.008, γ = 0.99, Q(s,a) = 0 (initial), r = −1, max Q(s',·) = 0.

- target = −1 + 0.99 × 0 = −1; δ = −1; new Q = 0 + 0.008 × (−1) = −0.008.

It takes hundreds of visits for a cell's value to approach −63. That is why the paper's small α needs so many episodes.

> Examiner: "With ε = 0, are SARSA and Q-learning the same?" Yes: the next action is then always the greedy one, so both targets coincide.

## 4. State discretization (*discrétisation*)

**Bin index** for one dimension with N equal bins over [low, high]:

i = floor( (x − low) / (high − low) × N ), then clip to [0, N − 1] (the value x = high would otherwise give N).

12 × 12 bins give 144 cells and a table of 144 × 3 = 432 values. Bin width: 0.15 in position, about 0.0117 in velocity.

**What it costs:**

- **Aliasing:** two different (x, v) in the same cell share one value but can have different futures. The cell is not a Markov state, so the Watkins-Dayan convergence guarantee no longer applies strictly. Q-learning on bins is a heuristic that usually works.
- **No generalization:** learning in one cell does not help its neighbour.
- **Coarse vs fine:** fewer bins learn faster but give a cruder policy; more bins give a finer policy but each cell is visited less. The best N depends on the episode budget (module 08 §1.3). Hypothesis H1 tests this.
- **Unreachable cells:** e.g. high positive speed at the far left. They keep their initial value forever. Show them in a visit-count heatmap.

> Examiner: "Why 12 bins?" Because the paper used 12. Then show your H1 result to say whether 12 is a good choice at your budget.

## 5. Tile coding (improvement B)

**Idea:** use n grids (*tilings*), each shifted by a fraction of a tile. A state falls in exactly one tile per tiling, so n tiles are *active*.

- **Value:** Q(s,a) = sum of the weights of the n active tiles for action a.
- **Update:** each active weight moves by (α/n)·δ. Dividing by n keeps the total step the same as one table (Sutton & Barto §9.5.4).
- **Offsets:** shift tiling i by i/n of a tile width. Sutton & Barto recommend asymmetric offsets (different shifts per dimension) to avoid diagonal artefacts. Check the exact recommendation in §9.5.4 before you quote it.
- **Coverage:** a shifted tiling needs one extra tile per dimension to cover the box, so m × m tiles become (m+1) × (m+1).
- **Memory:** n · (m+1)² · 3 weights. With 8 tilings of 8 × 8: 8 × 81 × 3 = 1,944 weights (vs 432 for the 12 × 12 table).

**Why it should help:** nearby states share some active tiles, so one update also improves their values (*generalization*); the overlapping tilings separate states more finely than any single tiling (*resolution*).

**Key property for your defence:** with **one** tiling and **no** offset, tile coding gives exactly the same values and updates as the plain grid. So the comparison isolates one change: the number of overlapping tilings. Use this as a unit test.

**Honesty point:** with several tilings, Q is a linear function of binary features. That is *function approximation*, not a table. The update becomes a semi-gradient update and the tabular guarantee no longer applies. Present it as a comparison against the mandatory tabular baseline.

**Reference result:** Sutton & Barto, Example 10.1, solve Mountain Car with semi-gradient Sarsa and 8 tilings. That is a textbook result, not a number to copy into your report.

> Examiner: "Is tile coding still tabular Q-learning?" No. Every tiling is a table, but the value is a sum over tables, so it is linear function approximation.

## 6. Exploration vs exploitation

**ε-greedy:** random action with probability ε, otherwise greedy, with ties broken at random. With 3 actions, the greedy action is chosen with probability 1 − ε + ε/3.

**Optimistic initialization explains why ε = 0.01 works.** All true Q-values are negative (section 2). A table initialised at 0 overestimates every untried action. Once an action is tried, its value drops below 0, so the greedy choice moves to untried actions. Most of the exploration in this project comes from the zero initialization, not from ε.

Consequences:

- Changing ε from 0.01 to 0.1 mostly adds noise to the training curve: more random actions during training, so lower training scores. That matches Table II (−166 at ε = 0.1).
- A Q-table initialised at −100 should learn much more slowly. That is a cheap control experiment if you want to prove the point.

**Decaying ε** (1.0 down to 0.01) is the standard alternative when initialization is not optimistic. With zero init it may add little; measure it rather than assume it.

> Examiner: "Why does your agent explore at all with ε = 0.01?" Zero initialization is optimistic because every true value is negative.

## 7. Reward shaping (improvement A)

**Problem:** the reward is −1 everywhere, so nothing guides the agent until it first reaches the flag.

**Potential-based shaping** (Ng, Harada and Russell, ICML 1999). Choose a function Φ(s) and learn with

r' = r + γΦ(s') − Φ(s).

**Theorem (informal):** if the extra reward has this form, the optimal policy of the shaped problem is the same as the original one. Any other form of bonus can change it; the classic failure is an agent that learns to farm the bonus instead of finishing.

**Why it is safe, intuitively:** over an episode the extra terms telescope. With γ = 1, their sum is Φ(s_end) − Φ(s_start), which does not depend on the path. You can check this numerically in a unit test.

**Choosing Φ from the physics (your derivation to defend).** From the dynamics, the gravity term −0.0025·cos(3x) is −dU/dx for

U(x) = (0.0025/3)·sin(3x).

So a natural mechanical energy is E(x, v) = ½v² + (0.0025/3)·sin(3x). The car must raise E to climb, which is exactly the paper's verbal idea (§III, §IV.B), now with a formula.

- **Approximation:** the simulator uses x' = x + v' (semi-implicit Euler), so E is only approximately conserved when no force is applied. Say so; it does not break the theorem, because the theorem holds for any Φ.
- **Range:** E is smallest at the valley bottom with v = 0 and largest at high speed. Compute E_min and E_max yourself from the bounds; it is a good check of your understanding.
- **Scaling:** use Φ(s) = c · (E(s) − E_max)/(E_max − E_min), so Φ ∈ [−c, 0]. c is a new hyperparameter; test 2-3 values.
- **At the flag** (terminated): set Φ(s') = 0. **At a time-out** (truncated): s' is a normal state, use Φ(s') as usual.
- **Evaluate with the original reward.** The shaped reward is only for learning. Every score in the report uses −1 per step.

**Link to initialization** (Wiewiora, JAIR 2003): potential-based shaping is equivalent to starting Q at Q₀(s,a) + Φ(s), given the same experience. With Φ ≤ 0, low-energy states start less optimistic than high-energy ones, which pushes the agent toward building energy. One subtlety for your discussion: your Φ uses the continuous (x, v), while the table only sees the cell. So the shaping term carries information from inside a cell that the table cannot represent. It may help for that reason too. That is a hypothesis, not an established fact.

> Examiner: "Can shaping make your agent worse?" With a non-potential bonus, yes, it can change the optimal policy. With potential-based shaping, the optimal policy is unchanged, but a badly scaled Φ can still slow learning. That is why you test several values of c.

## 8. Hyperparameters (*hyperparamètres*)

| Knob | Paper | Role | Theory to cite |
| --- | --- | --- | --- |
| α | 0.008 (0.05 tested) | Step size toward the target | Small α: stable but slow; large α: fast but noisy. Constant α breaks Robbins-Monro (module 05 §1.6) |
| "Decay" | 100 (10 tested), undefined | The paper says α should decrease | Your choice: decay α per episode, or per visit α = 1/(1 + n(s,a))^ω with 0.5 < ω ≤ 1 (Even-Dar & Mansour, JMLR 2003) |
| γ | 0.99 (0.55 tested) | Weight of the future | Effective horizon ≈ 1/(1 − γ): 100 steps at 0.99, about 2 at 0.55 |
| ε | 0.01 (0.1 tested) | Random actions | Section 6 |
| Bins N | 12 | Resolution | Section 4 |
| Tilings n, tiles m | — | Generalization and resolution | Section 5 |
| Shaping scale c | — | Strength of guidance | Section 7 |
| Episode budget | Not stated (Fig. 3 suggests about 500k) | How long each run learns | Results depend on it: compare methods at the same budget |

**Why γ = 0.55 fails (−200 in Table II).** With γ = 0.55, Q ≈ −(1 − 0.55^T)/0.45. For T = 10, 0.55^10 ≈ 0.0025, so every state 10 or more steps from the goal has Q ≈ −2.22. A state 20 steps away and a state 150 steps away look identical, so the agent cannot tell which actions bring it closer.

> Examiner: "Why did α = 0.05 beat α = 0.008 in your short runs but lose in the paper?" A larger α learns faster early; the paper probably trained far longer. Your budget experiment tests this.

## 9. Convergence (*convergence*)

**Theory** (Watkins & Dayan 1992; module 05 §1.6): tabular Q-learning converges to Q* if (1) every (s,a) is updated infinitely often, (2) step sizes satisfy Σα = ∞ and Σα² < ∞, (3) the problem is a finite Markov MDP.

**In this project:** (1) fails for unreachable cells; (2) fails with constant α; (3) fails because cells are not Markov. So there is **no guarantee**. Convergence must be shown empirically.

**Empirical convergence, defined precisely** (full details in the evaluation plan):

- the greedy evaluation curve stops improving (plateau), and
- the spread across seeds at the end of training is small, and
- episodes-to-threshold: the first evaluation point where the greedy mean reaches a level (−110, Gym's "solved" level) and stays there.

## 10. Evaluation (*évaluation*)

- **Never judge on training scores.** Training uses ε > 0 and, with shaping, a different reward. Evaluate greedily (ε = 0), with no updates, on a fixed set of start states.
- **Return = −episode length** in MountainCar-v0 (every step is −1). They are one metric. Report one, mention the other.
- **Success rate** = share of evaluation episodes that reach the flag before 200 steps. It separates "slow" from "never arrives".
- **Several seeds** (10 planned) with mean and 95% confidence interval. Few seeds can produce misleading conclusions (Henderson et al., AAAI 2018; Agarwal et al., NeurIPS 2021).
- **Gym's "solved" definition:** average return of −110 over 100 consecutive trials (OpenAI Gym wiki, Leaderboard). Use the same definition when you compare with the paper's −108.

## 11. Oral self-check (closed book)

1. Write the Q-learning update and name every term.
2. Why does the target drop the bootstrap term only when terminated?
3. Why are all correct Q-values in [−100, 0] at γ = 0.99?
4. Why is zero initialization optimistic here, and what does that imply for ε?
5. Give the bin-index formula with its edge case.
6. What is aliasing, and which guarantee does it break?
7. Why is tile coding with 8 tilings not tabular any more? What does it reduce to with 1 tiling?
8. State the potential-based shaping theorem and the telescoping argument.
9. Derive U(x) from the dynamics.
10. Why is episode length not a separate metric here?
11. Why must a shaped agent be evaluated on the original reward?
12. Why can't you claim "better" from one seed?

## References

Gymnasium MountainCar docs (https://gymnasium.farama.org/environments/classic_control/mountain_car/) · Sutton & Barto 2018, *RL: An Introduction*, 2nd ed., §6.5, §9.5.4, Ex. 10.1 (http://incompleteideas.net/book/the-book-2nd.html) · Ng, Harada, Russell 1999, ICML (https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html) · Wiewiora 2003, JAIR 19, *Potential-based shaping and Q-value initialization are equivalent* (https://www.jair.org/index.php/jair/article/view/10338) · Even-Dar & Mansour 2003, JMLR 5 (https://jmlr.org/papers/v5/evendar03a.html) · Pardo et al. 2018, ICML (https://proceedings.mlr.press/v80/pardo18a.html) · Agarwal et al. 2021, NeurIPS (https://arxiv.org/abs/2108.13264) · OpenAI Gym wiki, Leaderboard (https://github.com/openai/gym/wiki/Leaderboard) · Watkins & Dayan 1992, *Machine Learning* 8 and Henderson et al. 2018, AAAI (not re-opened today: check before citing).

**Next:** [09c — Architecture, roadmap, evaluation plan](09c-architecture-roadmap-evaluation.md) · [project hub](README.md#mountaincar-project-hub)
