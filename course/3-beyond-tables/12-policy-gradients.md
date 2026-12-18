# 12 — Policy gradients and actor-critic

> **Question:** can you learn the action directly, without a table of values?
> **You need:** [10](10-beyond-tables.md). **Maths:** [0c](../0-prerequisites/0c-maths-for-neural-networks.md), sections 2, 6 and 7.

## 1. The idea

**Intuition.** You throw darts with closed eyes, and somebody announces the score. After a good throw, do a little more of what you did. After a bad one, a little less. You never compute "the value of each gesture".

**Definition.** The policy is a network π(a|s). It outputs probabilities (discrete actions) or a centre and a width (motors).

```
change the weights in the direction that raises   ln π(a|s) × G
```

- **ln π(a|s)**: raising it makes the chosen action more likely.
- **G**: the return after the action. Large G, strong push.

| | Value methods (Q, DQN) | Policy methods |
|---|---|---|
| learns | how good each action is | what to do |
| actions | a short list | any motor value |
| exploration | ε-greedy, added by hand | built in: the policy is random |

## 2. REINFORCE

1. Play one episode. Keep states, actions, rewards.
2. Go backward and compute G for each step.
3. For every step, push ln π(a|s) by an amount proportional to G.
4. Throw the data away. Play again.

**Example.** Rewards 1, 1, 1 and γ = 0.9: G₂ = 1, G₁ = 1.9, G₀ = 1 + 0.9 × 1.9 = **2.71**.

## 3. The baseline: better than what?

**Problem.** If all returns are positive (100, 101, 99), every action gets pushed up. The signal drowns.

**Repair.** Subtract what you expected, V(s):

```
weight = G − V(s)          positive: better than expected; negative: worse
```

**Example.** With V = 100, the weights become 0, **+1**, **−1**. Now the good action goes up and the bad one goes down.

**Rule 1.** The baseline changes the noise, not the average direction. It must not depend on the action.

## 4. Actor-critic

```mermaid
flowchart LR
    S["state"] --> A["actor<br/>chooses the action"]
    S --> C["critic<br/>predicts V(s)"]
    A --> E["environment"]
    E -->|"r, s'"| D["advantage<br/>r + γV(s') − V(s)"]
    C --> D
    D -->|"more or less of this action"| A
    D -->|"correct the prediction"| C
```

**Intuition.** The actor plays. The critic says "better than I expected" or "worse". Both improve together.

The **advantage** is the TD error of [05](../1-foundations/05-td-prediction.md). You do not wait for the end of the episode.

**Example.** r = 1, γ = 0.9, V(s) = 2, V(s') = 1.8: 1 + 0.9 × 1.8 − 2 = **+0.62**. The action was better than expected, so it becomes more likely.

| | REINFORCE | Actor-critic |
|---|---|---|
| learns | after the episode | at each step, or each small batch |
| noise | high | lower |
| bias | none | yes, while the critic is wrong |

## 5. Continuous actions

1. The network gives μ, for example 0.4 of the maximum torque.
2. Draw the action from a Gaussian around μ with width σ.
3. If the result is good, move μ toward the action you drew.
4. During training σ usually shrinks: the robot becomes more precise.
5. On the real robot, send μ only, without noise.

**Rule 2.** Limit the action. Either clip it, or pass it through tanh. A motor cannot give 300%.

## 6. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | returns backward | 1, 1, 1 with γ = 0.9 gives 2.71, 1.9, 1 |
| 2 | policy with softmax | the probabilities of one state add up to 1 |
| 3 | sign test: one state, two actions, reward 1 for action 0 only | P(action 0) goes toward 1. If it goes to 0, your sign is wrong |
| 4 | REINFORCE on CartPole | mean length leaves 22 (random) |
| 5 | add the baseline | 5 seeds with and without; compare speed and spread |

**Trap.** Libraries **minimize**. You want to **maximize**, so the loss has a minus sign: loss = −ln π × weight. Step 3 catches this mistake.

**Trap.** When you train the actor, the advantage is a fixed number. Do not let the gradient flow into the critic through it.

I have not measured a reference result for this chapter yet, so none is given.

## 7. Link with MountainCar

At first every episode returns −200. Then G − V is about 0 and the gradient has no direction. Shaping ([09d](../2-mountaincar-paper/09d-reward-shaping.md)) gives it one.

## 8. Check yourself

1. G = 10 and V(s) = 12. Does the action become more or less likely?
2. Why is policy learning natural for motors?
3. Who learns from the advantage: the actor, the critic or both?

<details><summary>Answers</summary>

1. Less likely: 10 − 12 = −2, worse than expected.
2. The output is the command itself. No search over all possible actions.
3. Both. The actor changes its choice, the critic corrects its prediction.
</details>

**Source:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), chapter 13

**Next:** [13 — PPO and SAC](13-ppo-sac.md)
