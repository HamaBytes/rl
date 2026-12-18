# 11 — Deep Q-Networks (DQN)

> **Question:** how do you run Q-learning with a neural network without an explosion?
> **You need:** [06](../1-foundations/06-sarsa-q-learning.md), [10](10-beyond-tables.md). **Maths:** [0c](../0-prerequisites/0c-maths-for-neural-networks.md), sections 1 to 5.

## 1. The idea

**Definition.** DQN = Q-learning where a network replaces the table. State in, one value per action out.

| Q-table | DQN |
|---|---|
| read a line | run the network |
| move one number toward the target | move all the weights a little |
| other states do not change | similar states change too |

## 2. Two brakes against the explosion

```mermaid
flowchart LR
    E["environment"] -->|"s, a, r, s', end"| B["replay buffer<br/>50,000 memories"]
    B -->|"64 random memories"| L["loss: target − guess"]
    T["target network<br/>frozen copy"] -->|"value of s'"| L
    L -->|"gradient step"| O["online network"]
    O -->|"copy every 500 steps"| T
    O -->|"ε-greedy action"| E
```

| Brake | Problem | Image |
|---|---|---|
| **replay buffer** | consecutive steps look alike, so the network forgets the rest | revise mixed flashcards, not one chapter 100 times |
| **target network** | the target moves each time you correct the weights | shoot at a target that stands still, then move it |

**Rule 1.** The "end" stored in the buffer is `terminated`, never `truncated`. Same reason as in [05](../1-foundations/05-td-prediction.md), section 4.

## 3. The loss

```
y    = r + γ · max Q_target(s', ·)          (y = r if terminated)
loss = average of Huber( y − Q_online(s, a) )
```

- **Huber**: squares small errors and treats large errors linearly. One crazy sample cannot destroy the network.

**Example.** r = 1, γ = 0.99, target network gives [2.0, 3.5]: y = 1 + 0.99 × 3.5 = **4.465**.

## 4. Double DQN

**Problem.** max picks the luckiest guess. Ask 10 people to estimate a price and keep the highest answer: you always overestimate.

**Repair.** One network chooses the action, the other one gives its value.

**Example.** Online network [2.4, 2.2], target network [2.0, 3.5]. Online chooses action 0. Target values it at 2.0: y = 1 + 0.99 × 2.0 = **2.98**, instead of 4.465.

| Other variant | One line |
|---|---|
| Dueling | separates "is this state good?" from "which action is better?" |
| Prioritized replay | revises surprising memories more often |
| n-step | uses the target of [10](10-beyond-tables.md), section 1 |
| Rainbow | combines these and two more |

## 5. Real result: DQN is unstable

CartPole, 50,000 steps, greedy test every 2,500 steps, 3 seeds:

![Greedy test return of three DQN seeds, jumping up and down](../assets/11-dqn-seeds.png)

| Seed | Best | Last |
|---|---|---|
| 0 | 500 | 500 |
| 1 | 500 | 292 |
| 2 | 168 | 97 |

**Read it:** same program, three different stories. Seed 1 falls from 500 to 118 between two tests.

**Rule 2.** Save the best network during training, judged by a separate greedy test. Report all the seeds.

## 6. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | a network with 4 inputs and 2 outputs | a batch of 64 states gives a 64 × 2 result |
| 2 | the buffer | it never exceeds its size; the oldest memory leaves first |
| 3 | the target | the numbers of sections 3 and 4 |
| 4 | one training step on a fixed batch, repeated | the loss goes down; if not, stop here |
| 5 | the full loop | the test return leaves 20 (random) |
| 6 | remove one brake at a time | 5 seeds each; measure before you conclude |

**Starting values** (those of the result above): learning rate 0.0005, batch 64, buffer 50,000, γ = 0.99, ε from 1 to 0.05 in 10,000 steps, two hidden layers of 128.

## 7. Traps

| Symptom | Likely cause |
|---|---|
| values grow without limit | no target network, or the end flag is ignored |
| good, then collapse | normal for DQN: keep the best version |
| nothing on MountainCar | the flag is never reached: the buffer contains only −1 |

For MountainCar-v0, rl-baselines3-zoo lists tuned settings: 120,000 steps, learning rate 0.004, γ = 0.98, network 256 × 256.

## 8. Robotics link

**Limit.** The max needs a short list of actions. "Left / stop / right" works. A torque with any value from −2 to 2 does not. Continuous motors need [12](12-policy-gradients.md) and [13](13-ppo-sac.md).

## 9. Check yourself

1. What does each brake stabilize?
2. y if r = −1, γ = 0.9, target network [−10, −8], not terminated? And terminated?
3. Why is "best = 500" from one seed weak evidence?

<details><summary>Answers</summary>

1. Replay: the data. Target network: the target.
2. −1 + 0.9 × (−8) = −8.2. Terminated: −1.
3. Another seed of the same program never passed 168.
</details>

**Sources:** [Mnih et al., 2013](https://arxiv.org/abs/1312.5602) · [Double DQN](https://arxiv.org/abs/1509.06461) · [Dueling](https://arxiv.org/abs/1511.06581) · [Prioritized replay](https://arxiv.org/abs/1511.05952) · [Rainbow](https://arxiv.org/abs/1710.02298) · [zoo settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/dqn.yml) · results measured with torch 2.16

**Next:** [12 — Policy gradients](12-policy-gradients.md)
