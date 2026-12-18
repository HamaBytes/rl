# 03b — Dynamic programming

> **Question:** if you know the rules of the world exactly, how do you compute the best policy?
> **You need:** [03](03-values-bellman.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 5 and 7.
> **New words in this chapter:** model, sweep, policy evaluation, policy improvement, value iteration, bootstrapping.

## 1. When you can use it

**Rule 1.** Dynamic programming (DP) needs the model: P and R for every state and action. No model, no DP.

FrozenLake exposes its model. Moving right from square 0 on slippery ice:

| P[state 0][right] | Probability | Next square | Reward | Ends? |
|---|---|---|---|---|
| goes down | 1/3 | 4 | 0 | no |
| goes right | 1/3 | 1 | 0 | no |
| goes up, hits the wall | 1/3 | 0 | 0 | no |

You find this table in the attribute `P` of the *unwrapped* environment.

**Read it:** you ask for "right" and get down, right or up, each with probability 1/3.

## 2. The toolbox

| Method | Question | One sweep does | Trap |
|---|---|---|---|
| Policy evaluation | how good is π? | V(s) ← average over π | it does not improve π |
| Policy improvement | can I do better? | π(s) ← best action given V | V must match the current π |
| Policy iteration | best policy? | full evaluation, then improvement, repeat | each round is expensive |
| Value iteration | best policy? | V(s) ← max over actions | extract the policy only at the end |

## 3. Policy evaluation

**Idea.** Guess all values as 0. Apply the Bellman equation to every state, again and again. The guesses stop moving: those are the values.

```
V(s) ← Σ_a π(a|s) · Σ_s' P(s'|s,a) · [ R + γ·V(s') ]
```

**Example.** Start → Middle → Goal. Entering Goal gives +1, γ = 0.9. Update Start first, then Middle:

| Sweep | V(Start) | V(Middle) | Largest change |
|---|---|---|---|
| 0 | 0 | 0 | – |
| 1 | 0 + 0.9 × 0 = 0 | 1 + 0.9 × 0 = 1 | 1 |
| 2 | 0 + 0.9 × 1 = **0.9** | **1** | 0.9 |
| 3 | 0.9 | 1 | 0 → stop |

Meaning: value moves backward from the goal, one state per sweep in this order. If you update Middle first, sweep 1 is enough and sweep 2 only confirms it.

**New word: bootstrapping.** In sweep 1, V(Start) was computed from V(Middle) = 0, which was still wrong. Building an estimate from another estimate is called *bootstrapping*. It works here because the errors shrink at each sweep. You meet it again in [05](05-td-prediction.md).

## 4. Two roads to the optimum

```mermaid
flowchart LR
    subgraph PI["Policy iteration"]
        direction TB
        A1["start with any π"] --> E1["evaluate π fully"]
        E1 --> I1["improve: π ← greedy(V)"]
        I1 --> C1{"π changed?"}
        C1 -- yes --> E1
        C1 -- no --> D1["optimal"]
    end
    subgraph VI["Value iteration"]
        direction TB
        A2["V = 0"] --> B2["V(s) ← max over actions"]
        B2 --> C2{"largest change < θ?"}
        C2 -- no --> B2
        C2 -- yes --> D2["π ← greedy(V): optimal"]
    end
```

**Rule 2 (policy improvement).** Acting greedily on V^π gives a policy at least as good as π. If nothing changes, π is optimal.

**Rule 3 (Generalized Policy Iteration).** Alternate "estimate values" and "act greedier", even partially, and you move toward the optimum. The learning methods of [04](04-monte-carlo.md) and [06](06-sarsa-q-learning.md) follow this pattern without a model.

## 5. Build it yourself: value iteration

| # | Step | Why |
|---|---|---|
| 1 | start with V = 0 for every state | any start works; zeros are simple |
| 2 | for one state, compute the value of **each** action: Σ p·(r + γ·V(s')) | this is the one-step lookahead |
| 3 | drop V(s') when the transition ends the episode | nothing comes after the goal or a hole |
| 4 | store the best action value in V(s), remember the largest change of the sweep | the change tells you when to stop |
| 5 | repeat sweeps until the largest change is below 10⁻¹⁰ | smaller threshold, more sweeps |
| 6 | only now read the policy: best action of each state | round to 8 decimals first, so ties stay stable |

Build the lookahead (step 2) as its own function: evaluation, improvement and value iteration all use it.

**Check your build.** γ = 0.99, slippery 4×4: V(start) = **0.542**, V of the square next to the goal = **0.863**.

Results on slippery FrozenLake:

| γ | Policy iteration | Value iteration | Same policy? | Success in 100 steps (exact) |
|---|---|---|---|---|
| 0.99 | 7 rounds | 420 sweeps | yes | **74.0%** |
| 0.9 | 6 rounds | 110 sweeps | yes | 73.0% |
| 0.5 | 5 rounds | 23 sweeps | yes | 44.7% |

![Values spreading from the goal during value iteration on slippery FrozenLake](../assets/02-value-iteration.png)

**Read it:**

- Values spread from the goal outward, as in the 3-state example.
- Next to holes, arrows point **away** from the hole. A push against a wall can only slip sideways, which is safe.
- A simulation of 20,000 episodes gives 73.9%, which agrees with the exact 74.0%.
- Without the 100-step limit the same policy succeeds 82.4% of the time. The time limit costs 8 points.

**Rule 4.** Keep **74%** as the reference for [04](04-monte-carlo.md) to [07](07-evaluation.md). A learner that gets 73% is nearly perfect, not "27% wrong".

## 6. Limits

| Limit | Consequence |
|---|---|
| needs P and R | rarely available for a real robot |
| one sweep costs \|S\| × \|A\| × (next states) | impossible for large state spaces |
| needs a finite list of states | continuous states must be gridded first |

**Curse of dimensionality.** 12 bins for each of 12 joint variables = 12¹² ≈ 8.9 × 10¹² cells.

## 7. Robotics link

- DP on a fine grid solves small control problems offline: pendulum swing-up, motor positioning. The result is a lookup table for a microcontroller.
- MountainCar's physics are known, so DP can give a **reference score** for your Q-learning agent ([09i](../2-mountaincar-paper/09i-next-level-paper.md), contribution C2).

## 8. Exercises

1. Why does value iteration need more sweeps when γ is larger?
2. With γ = 0.5 the policy succeeds only 44.7% of the time. Why does it accept more risk?
3. Why should you round the action values before `argmax`?
4. Print `P` for `is_slippery=False`. How many outcomes does each action have?

<details><summary>Answers</summary>

1. Each sweep shrinks the error by at least a factor γ. 0.99 shrinks slowly, 0.5 quickly.
2. A far reward is worth almost nothing (0.5¹⁰ ≈ 0.001), so short risky paths look better than long safe ones.
3. Equal actions can differ by 10⁻¹⁶. Without rounding, the policy can flip between ties and policy iteration may never stop.
4. One, with probability 1.
</details>

## Cheat sheet

- Model known → DP. Model unknown → [04](04-monte-carlo.md), [05](05-td-prediction.md), [06](06-sarsa-q-learning.md).
- Policy iteration: few expensive rounds. Value iteration: many cheap sweeps. Same answer.
- Evaluate + improve = the engine of all RL.

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), chapter 4 · results measured on gymnasium 1.4.0

**Next:** [04 — Monte Carlo](04-monte-carlo.md)
