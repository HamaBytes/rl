# 10 — Beyond tables

> **Question:** what do you do when there are too many states for a table?
> **You need:** [06](../1-foundations/06-sarsa-q-learning.md), [08](../2-mountaincar-paper/08-discretization-tile-coding.md). **Maths:** [0c](../0-prerequisites/0c-maths-for-neural-networks.md), sections 1, 2 and 4.

## 1. How far should you look before learning?

**Intuition.** You judge a restaurant. One-step learning: judge after the first bite and trust your old opinion for the rest. Monte Carlo: judge only after the dessert. The **n-step** method waits for n bites.

```
target = r1 + γ·r2 + … + γ^(n−1)·rn  +  γ^n · V(state after n steps)
         └──── n real rewards ────┘     └── old guess for the rest ──┘
```

| n | Name | Bias | Variance |
|---|---|---|---|
| 1 | TD(0) | high: trusts a guess a lot | low |
| 4 to 8 | n-step | medium | medium |
| whole episode | Monte Carlo | none | high |

**Example.** Rewards −1, −1, −1, γ = 0.9, V(s1) = −4, V(s3) = −5.

- n = 1: −1 + 0.9 × (−4) = **−4.6**
- n = 3: −1 − 0.9 − 0.81 + 0.729 × (−5) = −2.71 − 3.645 = **−6.355**

The second target contains three facts and only 73% of a guess.

**Reference result.** Random walk with 19 states, first 10 episodes, 50 seeds, best α for each n:

| n | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| error | 0.346 | 0.281 | **0.270** | 0.282 | 0.315 |

**Rule 1.** A middle n is often best. The same compromise returns as λ in PPO ([13](13-ppo-sac.md)).

## 2. Eligibility traces

**Intuition.** Something good happens. Who deserves the credit? The states you visited recently, and the most recent ones most. Each state leaves a **footprint** that fades with time.

1. Visit a state: its footprint grows by 1.
2. Compute the surprise δ.
3. Correct **every** state by α × δ × its footprint.
4. Multiply all footprints by γ × λ.

λ = 0 gives one-step TD. λ = 1 is close to Monte Carlo.

## 3. Replace the table by a function

**Intuition.** A table is a phone book: one line per person, and no line for a stranger. A function is a rule such as "taller people weigh more". It answers for people it never met. This is **generalization**.

```mermaid
flowchart TD
    Q{"How many states?"} -- "few, countable" --> T["table"]
    Q -- "2 to 4 real numbers" --> TC["tile coding"]
    Q -- "many sensors, images" --> N["neural network"]
```

**Linear function.** Describe the state by features φ, for example [1, position, velocity]. Give each feature a weight:

```
Q(s, a) = w1·φ1 + w2·φ2 + w3·φ3
```

**Update**, the line of [0a](../0-prerequisites/0a-maths-for-rl.md), section 8, shared between weights:

```
each weight ← weight + α · δ · its feature
```

A feature that was 0 did not take part in the decision, so its weight does not move. Tile coding is this formula with features equal to 0 or 1.

**Example.** Features [1, 0.5], weights [2, 4], target 6, α = 0.1:

1. Guess: 2 × 1 + 4 × 0.5 = 4
2. δ = 6 − 4 = 2
3. Weights: 2 + 0.1 × 2 × 1 = **2.2**, and 4 + 0.1 × 2 × 0.5 = **4.1**
4. New guess: 2.2 + 2.05 = **4.25**, closer to 6

**Why "semi-gradient"?** The target also contains a guess that depends on the weights. We ignore that dependence and treat the target as a fixed number.

## 4. The deadly triad

**Rule 2.** Three ingredients together can make the values explode:

| Ingredient | What it means |
|---|---|
| function approximation | changing one state changes its neighbours |
| bootstrapping | the target contains a guess |
| off-policy learning | you learn about another behaviour than the one you execute |

**Intuition.** A microphone in front of its own loudspeaker. The error enters, gets amplified, and comes back. Q-learning with a neural network has all three. Chapter [11](11-dqn.md) adds the brakes.

## 5. Real result: a linear agent is limited

Linear SARSA on CartPole, 1,000 episodes, 15 features (a constant, the 4 scaled sensors, and their products):

| Seed | First 100 episodes | Last 100 episodes |
|---|---|---|
| 0 | 19 steps | 55 |
| 1 | 23 | 68 |
| 2 | 19 | 48 |

Measured again on 23 Dec 2026 with gymnasium 1.4.0. Over 10 seeds (0 to 9), the last 100 episodes average **78 steps**, from 48 to 151 depending on the seed.

**Read it:** it learns, but it stays far from the maximum of 500. These features, with this budget, are not enough. The spread between seeds is large, so three seeds alone would give a poor picture ([07](../1-foundations/07-evaluation.md), section 4).

## 6. Build it yourself

1. Update only: reproduce the example of section 3 (4 → 4.25).
2. n-step prediction on the 19-state random walk, with n = 1, 4, 16. Check that n = 4 wins.
3. Linear SARSA on CartPole. Scale the sensors first, so that every feature has a size near 1.

**Trap.** Without scaling, a large feature dominates the update and the weights can diverge.

## 7. Robotics link

A joint angle, a speed and a current are real numbers. A robot never sees exactly the same state twice, so generalization is not optional. Tile coding is still a strong choice for 2 to 4 sensors on a microcontroller.

## 8. Check yourself

1. What are the two extreme values of n called?
2. Why can a table not use camera images as states?
3. Which ingredient of the triad does SARSA remove?

<details><summary>Answers</summary>

1. TD(0) for n = 1, Monte Carlo for the whole episode.
2. Almost every image is new, so almost every line of the table stays empty.
3. Off-policy learning: SARSA learns about the policy it executes.
</details>

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), chapters 7, 9, 10, 11.3 and 12 · results measured on gymnasium 1.4.0

**Next:** [11 — Deep Q-Networks](11-dqn.md)
