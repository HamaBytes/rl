# 05 — The TD family: TD(0), SARSA, Q-learning, Expected SARSA

> **Question:** which TD algorithm should you use, and when is it guaranteed to work?
> **You need:** [03](03-monte-carlo.md), [04](04-q-learning.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 5, 6 and 8.

## 1. Where TD sits

**Rule 1.** TD = sampling (like Monte Carlo) + bootstrapping (like dynamic programming).

```mermaid
flowchart TD
    Q1{"Uses a model?"} -- yes --> DP["Dynamic programming<br/>bootstraps, no samples"]
    Q1 -- no --> Q2{"Uses its own estimate<br/>of the next state?"}
    Q2 -- no --> MC["Monte Carlo<br/>waits for the real return"]
    Q2 -- yes --> TD["TD<br/>updates at every step"]
    TD --> Q3{"Which next action<br/>is in the target?"}
    Q3 -- "the one taken" --> SA["SARSA"]
    Q3 -- "the best one" --> QL["Q-learning"]
    Q3 -- "the average" --> ES["Expected SARSA"]
```

TD(0) prediction, for a fixed policy:

```
V(s) ← V(s) + α·[ r + γ·V(s') − V(s) ]
```

## 2. Monte Carlo or TD

| | Monte Carlo | TD |
|---|---|---|
| target | the real return G | r + γV(s') |
| updates | at the end of the episode | at every step |
| bias | none (first-visit) | yes: V(s') can be wrong |
| variance | high: many random rewards | low: one random reward |
| never-ending tasks | no | yes |
| states not Markov | suffers less | suffers more |

**Rule 2.** Monte Carlo: no bias, high variance. TD: some bias, low variance. Both words are explained step by step in [05b](05b-markov-bootstrapping-bias.md).

## 3. One line changes

| Algorithm | Future term in the target | Learns the value of | Type |
|---|---|---|---|
| SARSA | Q(s', a'), a' = the next action really taken | the policy it follows, exploration included | on-policy |
| Q-learning | max_a' Q(s', a') | the greedy policy | off-policy |
| Expected SARSA | Σ_a' π(a'\|s')·Q(s', a') | policy π | on-policy if π is the one it follows |

- **On-policy:** it evaluates the policy that collects the data.
- **Off-policy:** it evaluates another policy than the one that collects the data.
- SARSA is named after its data: S, A, R, S', A'.

**Example.** Q(s,a) = 0.4, r = −1, Q(s',·) = [0.2, 0.9, 0.5]. The next action taken is a' = 0. α = 0.5, γ = 1, ε = 0.3.

| | Future term | Target | New Q(s,a) |
|---|---|---|---|
| SARSA | 0.2 | −0.8 | 0.4 + 0.5 × (−1.2) = **−0.2** |
| Q-learning | 0.9 | −0.1 | 0.4 + 0.5 × (−0.5) = **0.15** |
| Expected SARSA | 0.1×0.2 + 0.8×0.9 + 0.1×0.5 = 0.79 | −0.21 | 0.4 + 0.5 × (−0.61) = **0.095** |

The probabilities are ε/3 = 0.1 for each action, plus 0.7 for the greedy one.

**Read it:** SARSA is the pessimist (the bad action happened), Q-learning the optimist, Expected SARSA the average.

## 4. The cliff: safe or optimal?

Grid of 4 × 12. Every step costs −1. The cliff costs −100 and sends you back to the start. ε stays at 0.1.

![Training reward and greedy paths of Q-learning and SARSA on CliffWalking](../assets/05-cliff-walking.png)

Measured over 50 seeds, α = 0.5, γ = 1, 500 episodes:

| | Reward per episode while training (last 100) | Greedy path from the averaged table |
|---|---|---|
| Q-learning | −49.2 | 13 steps, along the edge (optimal) |
| SARSA | **−26.3** | 17 steps, along the top (safe) |

**Rule 3.** Q-learning finds the best path but pays for its exploration. SARSA includes its own mistakes and stays away from danger.

This reproduces the effect in Sutton & Barto, Example 6.6. If ε falls to 0, both converge to the optimal path.

## 5. Maximization bias

**Idea.** Take the max of several noisy guesses and you pick the luckiest one, not the best one.

**Example.** Three actions are all worth 0. Noisy estimates: −0.3, +0.4, +0.1. The max says **+0.4**; the truth is 0.

**Rule 4.** Double Q-learning fixes this with two tables: one chooses the action, the other gives its value.

The same idea returns in Double DQN ([11](../3-beyond-tables/11-dqn.md)), and as twin critics in SAC ([13](../3-beyond-tables/13-ppo-sac.md)).

## 6. When is convergence guaranteed?

**Rule 5.** Tabular Q-learning converges to Q\* with probability 1 if all three conditions hold:

| # | Condition | In plain words | Often broken by |
|---|---|---|---|
| 1 | every (s,a) is updated forever | never stop exploring | ε that falls to 0 |
| 2 | Σα = ∞ and Σα² < ∞ | steps big enough to arrive, small enough to settle | a constant α |
| 3 | finite MDP, bounded rewards | states are really Markov | coarse discretization |

| Step size | Σα = ∞ | Σα² < ∞ | Valid? |
|---|---|---|---|
| constant 0.1 | yes | no | no: Q keeps moving |
| 1/n | yes | yes | yes |
| 1/n^0.8 | yes | yes | yes |
| 1/√n | yes | no | no |

(n = number of visits to that (s,a).)

**Rule 6.** 1/n is valid but can be very slow. Even-Dar & Mansour (2003) prove that its convergence time can grow exponentially with 1/(1 − γ). With 1/n^ω and ω between ½ and 1, the growth is only polynomial.

**In practice** people use a constant α. You lose the guarantee, not the usefulness. Show convergence with curves and several seeds ([06](06-evaluation.md)).

## 7. Real results on slippery FrozenLake

20,000 episodes, 5 seeds, 1,000 greedy test episodes each, settings of [04](04-q-learning.md), section 9:

| Method | Success (mean ± std) |
|---|---|
| Q-learning | 73.4% ± 0.4 |
| SARSA | 73.4% ± 0.5 |
| Expected SARSA | 73.2% ± 0.5 |

**Read it:** no measurable difference here. The methods differ when exploration is large **and** mistakes are expensive, as on the cliff.

**Application.** With ε = 0.01 and 3 actions, the next action is greedy 99.3% of the time. So on MountainCar, SARSA and Q-learning make almost the same updates.

## 8. Choose

```mermaid
flowchart TD
    A{"Is a mistake during<br/>training dangerous?"} -- yes --> S["SARSA or Expected SARSA"]
    A -- no --> B{"Do you want the best<br/>final policy?"}
    B -- yes --> Q["Q-learning"]
    Q --> C{"Very noisy rewards?"}
    C -- yes --> D["Double Q-learning"]
    C -- no --> K["keep Q-learning"]
```

## 9. Robotics link

If a robot learns on real hardware, its exploration breaks things. On-policy methods account for that risk while learning. In simulation a fall is free, so off-policy methods and their better data reuse win.

## 10. Exercises

1. Q(s,a) = 0, r = −1, Q(s',·) = [−2, −1, −3], a' = 2, α = 0.1, γ = 0.9, ε = 0.3. Compute the three updates.
2. With ε = 0, are SARSA and Q-learning the same?
3. On the cliff, multiply ε by 0.99 per episode, with no floor. What happens to the gap?
4. Why is bootstrapping risky when one cell mixes several real states?

<details><summary>Answers</summary>

1. SARSA: target −3.7, new Q = −0.37. Q-learning: −1.9, −0.19. Expected SARSA: 0.1×(−2) + 0.8×(−1) + 0.1×(−3) = −1.3, target −2.17, new Q = −0.217.
2. Nearly. Both targets use the greedy value. Small caveat: SARSA picks a' before the update, Q-learning after it, so behaviour can differ when s' = s.
3. Predict first: the gap should close, because SARSA's policy becomes greedy. Then measure it.
4. The target copies the value of a mixed cell into its neighbours, so the error spreads.
</details>

## Cheat sheet

- SARSA: Q(s',a'). Q-learning: max Q(s',·). Expected SARSA: average.
- On-policy = evaluates what it does. Off-policy = evaluates something else.
- The max overestimates; two estimators fix it.
- Guarantee = visit everything + shrinking α + Markov states.

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), sections 6.1-6.7 and Example 6.6 · [Even-Dar & Mansour, 2003](https://jmlr.org/papers/v5/evendar03a.html) · results measured on gymnasium 1.4.0

**Next:** [05b — Non-Markov states, bootstrapping, bias](05b-markov-bootstrapping-bias.md)
