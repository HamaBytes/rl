# 07c — FrozenLake lab: from zero to a full study

> **Use:** one complete small project on the foundations. It started as the preparation sheet for the lab of 25 Nov 2026.
> **You need:** [00](00-gymnasium.md) to [07](07-evaluation.md). **Time:** one afternoon.

## 1. The world

```
S . . .        S start      . ice
. H . H        H hole       G goal, reward 1
. . . H        every other reward is 0
H . . G        actions: 0 left, 1 down, 2 right, 3 up
```

| Setting | Behaviour |
|---|---|
| `is_slippery=False` | you go where you ask |
| `is_slippery=True` | asked direction or one of its two sides, 1/3 each |

## 2. The path

```mermaid
flowchart LR
    A["1 Random agent<br/>baseline"] --> B["2 No slip<br/>check the code"]
    B --> C["3 Slippery<br/>same code"]
    C --> D["4 DP<br/>reference score"]
    D --> E["5 Change one knob<br/>α, γ, ε"]
    E --> F["6 SARSA and MC<br/>compare"]
    F --> G["7 One-page report"]
```

| Step | Do | Reference result |
|---|---|---|
| 1 | random policy, slippery, 20,000 episodes | 1.5% |
| 2 | Q-learning, 2,000 episodes, no slip | 100% on 5 seeds |
| 3 | Q-learning, 20,000 episodes, slippery | 73.4% ± 0.4 |
| 4 | value iteration | 74.0% |
| 5 | α = 0.01, 0.1, 0.8 | 0.1 best at this budget ([06](06-sarsa-q-learning.md), section 7) |
| 6 | SARSA, Monte Carlo | 73.4% and 26.9% |

**Rule.** If step 2 is not near 100%, stop and fix the code. Do not tune a bug.

## 3. Build order

1. Build the agent of [06](06-sarsa-q-learning.md), section 8.
2. No slip, 2,000 episodes, ε × 0.998 per episode. The greedy policy must score **1.0**.
3. Print the policy as a 4 × 4 grid of arrows. Arrows on holes and on the goal mean nothing.
4. Change only `is_slippery`. Do not touch the agent.
5. If step 2 fails, print δ for 20 updates and compare by hand.

## 4. Understand what you see

| Observation | Explanation |
|---|---|
| no learning during the first episodes | reward 1 exists only at the goal; until you reach it, every target is 0 |
| 74% is the ceiling, not 100% | the ice can push even a perfect player into a hole |
| arrows point into walls | a push against a wall can only slip sideways, which avoids the hole |
| training score below test score | training still explores |

## 5. Report template

1. **Question:** one sentence.
2. **Setup:** environment, settings, α, γ, ε schedule, episodes, seeds.
3. **Table:** method, success mean ± std, number of seeds, number of test episodes.
4. **Figure:** learning curves with a band over the seeds.
5. **Analysis:** fastest, most stable, distance to 74%, and the reason for each.

## 6. Go further

- `FrozenLake8x8-v1`: 64 states, 200-step limit. Which knob must change first?
- `Taxi-v4`: 500 states, 6 actions.
- `CliffWalking-v1`: see the SARSA and Q-learning difference yourself.

**Next:** [08 — Discretization and tile coding](../2-mountaincar-paper/08-discretization-tile-coding.md)
