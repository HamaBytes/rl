# 18 — RL for IoT

> **Question:** which decisions of a connected sensor can it learn by itself?
> **You need:** [0a](../0-prerequisites/0a-maths-for-rl.md), [01](../1-foundations/01-bandits.md) (bandits) and [06](../1-foundations/06-sarsa-q-learning.md). No deep learning.

## 1. Where RL fits in an IoT system

| Decision | State | Action | Reward |
|---|---|---|---|
| radio channel or data rate | often none | channel | +1 if acknowledged |
| how often to measure | battery, hour | sleep time | information − penalty when empty |
| heating, ventilation | temperatures, hour | on/off, level | −energy − discomfort |
| what to send | age of the last message | send or wait | freshness − energy |

```mermaid
flowchart LR
    subgraph Node["Node: milliwatts"]
        N["small policy<br/>table"]
    end
    subgraph Edge["Gateway"]
        G["collects data<br/>local decisions"]
    end
    subgraph Cloud["Server, e.g. ThingsBoard"]
        D["history"] --> S["simulator + training"]
        S --> V["test"]
    end
    N -->|"MQTT: state, action, reward"| G --> D
    V -->|"new policy, signed"| G --> N
```

**Rule 1.** Decide on the node, learn on the server. The node must still work without a network.

## 2. Energy, the physics of IoT

```
energy (J) = power (W) × time (s)          power = voltage × current
```

**Example** (round illustrative values; use your datasheet):

| Activity | Power | Time | Energy |
|---|---|---|---|
| compute a decision | 3.3 V × 40 mA = 132 mW | 0.3 ms | **0.04 mJ** |
| send one message | 3.3 V × 120 mA = 396 mW | 50 ms | **19.8 mJ** |
| sleep for 1 minute | 3.3 V × 10 µA = 33 µW | 60 s | **2 mJ** |

**Read it:** one message costs as much as 500 decisions. Thinking is cheap, talking is expensive. An agent that avoids one useless message pays for itself.

**Battery life** = energy stored / mean power. A 2,000 mAh battery with a mean current of 1 mA lasts 2,000 h ≈ **83 days** (in theory).

## 3. Bandits: RL without states

**Intuition.** Four coffee machines, one gives better coffee. Each coffee spent testing a bad machine is lost. Never testing means you may miss the best one.

**Definition.** A multi-armed bandit has actions and rewards but no state. It is Q-learning with one row and no future:

```
Q(a) ← Q(a) + step × (reward − Q(a))
```

| Strategy | Rule | Good when |
|---|---|---|
| ε-greedy | best one, but 5% random | simple, always works a little |
| UCB | best of (mean + bonus for rarely tried) | the world does not change |
| constant step | recent results count more | **the world changes** |

```
UCB score = mean + √( 2 · ln(t) / n )
```

- **t**: total tries. **n**: tries of this channel. Few tries give a large bonus: "I do not know you yet".

**Example.** t = 100. Channel A: mean 0.8, n = 80 gives 0.8 + 0.34 = **1.14**. Channel B: mean 0.5, n = 5 gives 0.5 + 1.36 = **1.86**. UCB tries B, because B is still unknown.

**Memory of a constant step.** It remembers about 1/step results. With 0.05, about the last **20** messages.

## 4. Real result: a channel gets jammed

Four channels deliver 55%, 70%, 90% and 60% of the messages. After 2,000 messages, the best channel falls to 30%. Mean of 200 runs.

![Delivery rate over time for four strategies; the best channel is jammed halfway](../assets/18-bandit.png)

| Strategy | Before | After | Best possible |
|---|---|---|---|
| random | 68.7% | 53.6% | 90% / 70% |
| ε-greedy, average of all history | 86.7% | **44.7%** | |
| UCB | 85.5% | 54.6% | |
| ε-greedy, constant step, start at 0 | 71.9% | 67.2% | |
| ε-greedy, constant step, **start at 1** | **88.0%** | **67.1%** | |

**Read it:**

1. The full average is worse than random after the jam. 2,000 old successes hide the present.
2. The constant step forgets, so it recovers.
3. Starting at 0 made it stay for a long time on the first channel that worked. Starting at 1 (optimistic) forces a test of each channel. Same idea as in [01](../1-foundations/01-bandits.md), section 5.

**Rule 2.** In a changing world, a perfect memory is a defect.

For LoRaWAN, Li et al. (2022) select channel and spreading factor on the device with simple arithmetic and only the acknowledgements.

## 5. A solar node: when should it measure?

Now the decision changes the future, so you need states.

| Element | Choice |
|---|---|
| state | battery level (10 cells), and maybe the hour (24) |
| action | 1, 4, 12 or 60 measurements per hour |
| reward | ln(measurements + 1), or −5 if the battery is empty |
| end | never: a node lives on |

**Why a logarithm?** From 1 to 4 measurements per hour you learn a lot. From 57 to 60, almost nothing. ln gives exactly this decreasing value: ln 2 = 0.69, ln 5 = 1.61, ln 13 = 2.56, ln 61 = 4.11.

**Units below are illustrative.** Battery 100, base cost 0.5 per hour, 0.1 per measurement. Sun from 6 h to 18 h, with a random sky each day. Test: 1,000 days of the same weather for all.

| Policy | Reward per hour | Measurements per day | Dead hours |
|---|---|---|---|
| fixed, 4 per hour | 1.61 | 96 | 0% |
| fixed, 12 per hour | 2.48 | 285 | 1.1% |
| fixed, 60 per hour | −3.47 | 241 | **83.2%** |
| **battery thresholds, by hand** | **2.58** | 368 | 0% |
| Q-learning, battery only, 3,000 days | 2.33 | 373 | 1.6% |
| Q-learning, battery only, 20,000 days | 2.40 | 373 | 1.3% |
| Q-learning, battery + hour, 3,000 days | 1.79 to 2.02 | about 375 | 3.2 to 6.9% |
| Q-learning, battery + hour, 20,000 days | 2.31 | 370 | 1.0% |

The hand rule: below 15 → 1 per hour; below 40 → 4; below 80 → 12; above → 60.

**Read it, honestly:**

1. A simple hand rule beats Q-learning here. Always test the hand rule.
2. More state did not help. The hour multiplies the table by 24, so each cell is visited 24 times less.
3. 3,000 days are 8 years. **Never** learn this from zero on the real node. Learn in a simulator built from your logs.
4. The agent does not see the weather. Two identical states have different futures: the state is not Markov.

**When can RL beat the hand rule?** When there are more variables than you can tune, when each node has another place and another sun, or when the forecast is available. ACES (Fraternali et al., 2019) deployed 60 real nodes for two weeks with RL and transfer learning. They report 0.1% of dead time.

**Rule 3.** The reward decides the behaviour. Rioual et al. (2021) compare several reward functions for this problem and find a large influence. Change the −5 and look at what moves.

## 6. Learn from logs you already have

Your ThingsBoard history contains (state, action, reward, next state). Can you learn without new experiments? This is **offline RL**.

**Danger.** If the logs contain only "4 per hour", they say nothing about "60 per hour". Q-learning will still invent a value, and the max will choose the most optimistic invention.

**Safe first use of logs:** build the simulator (sun, consumption, losses), train inside it, then compare with the logs.

**Rule 4.** Log the **action** and the decision rule, not only the sensors. Without actions, the data is useless for RL.

## 7. Security

Measured examples of the first two attacks are in [21](../5-security-and-projects/21-rl-for-cybersecurity.md), sections 3 and 4.

| Attack | Effect | Defence |
|---|---|---|
| false sensor messages | the agent learns a wrong world | authentication (TLS), range checks |
| selective jamming | it pushes the agent to one channel | a floor on exploration, alarms |
| false policy update | control of your device | signed updates ([17](17-policy-on-microcontroller.md), section 9) |

## 8. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | the 4-channel bandit with averages | about 87% before the jam |
| 2 | the jam | it falls below random |
| 3 | constant step, then start at 1 | recovers to about 67% |
| 4 | the solar node: battery only, no learning | fixed 60 per hour is dead most of the time |
| 5 | your own hand rule | write down its score **before** RL |
| 6 | Q-learning | compare with step 5 on the same weather |
| 7 | real logs from one node | replace the simulated sun |

## 9. Check yourself

1. Step 0.01: how many messages does it remember?
2. 5 mJ per message, 100 messages per day, battery of 10 kJ. How many days for the radio alone?
3. Why does the node need no `terminated`?
4. Your logs contain one action only. What can you learn?

<details><summary>Answers</summary>

1. About 100.
2. 0.5 J per day, so 20,000 days. Sleep current and self-discharge will decide, not the radio.
3. Its life does not end with an episode. The future always counts, so you always bootstrap.
4. The dynamics of the world under this action (sun, consumption), but not the effect of the other actions.
</details>

**Sources:** [ACES, 2019](https://arxiv.org/abs/1909.01968) · [Rioual et al., 2021](https://arxiv.org/abs/2106.01114) · [Li et al., 2022, LoRaWAN](https://arxiv.org/abs/2208.01824) · [Levine et al., 2020, offline RL](https://arxiv.org/abs/2005.01643) (abstracts) · results: own simulations

**Next:** [19 — Safe RL on hardware](19-safe-rl-on-hardware.md)
