# 21 — RL for cybersecurity (defence)

> **Question:** what changes when the world contains somebody who wants your agent to fail?
> **You need:** [01](../1-foundations/01-bandits.md), [02](../1-foundations/02-states-markov-mdp.md), [03b](../1-foundations/03b-dynamic-programming.md) for section 5. Useful: [18](../4-embedded-iot-robotics/18-rl-for-iot.md).
> **New words in this chapter:** adversary, false alarm, precision, mixed strategy, worst case, poisoning.

**Legal rule.** Test only on your own devices and your own network, or with written permission. Do not transmit a jamming signal: it is illegal in many countries. In this chapter "jamming" is always simulated in software.

## 1. Nature or adversary

**Definition.** An *adversary* is an agent whose goal is your failure. Nature changes without looking at you. An adversary looks at you, then changes.

| | Nature (chapters 01 to 20) | Adversary |
|---|---|---|
| reacts to your policy | no | **yes** |
| the past predicts the future | often | only until the adversary changes its method |
| a predictable policy is | fine | a weakness |
| judge a policy by | its average result | its result against the **worst** adversary |

Where a defender takes repeated decisions:

| Decision | State | Action | Reward |
|---|---|---|---|
| radio channel | often none | channel | message delivered |
| which alert to inspect | source, hour, queue length | one alert | real attack found |
| suspicious device | suspicion level | watch, limit, isolate | −outage − damage |
| login attempts | recent failures | accept, slow down, block | −attack passed − honest user blocked |

## 2. Why alerts are mostly false

Before any learning, you need one calculation.

- $A$: an event is an attack. $P(A)$: the share of attacks among all events.
- $d$: detection rate, the probability of an alarm when there is an attack.
- $f$: false alarm rate, the probability of an alarm when there is **no** attack.
- *Precision*: the probability that an alarm is a real attack.

**Derivation.** Take $n$ events.

1. Attacks: $n\,P(A)$. Alarms from attacks: $n\,P(A)\,d$.
2. Normal events: $n\,(1-P(A))$. Alarms from them: $n\,(1-P(A))\,f$.
3. Precision = real alarms divided by all alarms, and $n$ cancels:

$$\text{precision} = \frac{P(A)\,d}{P(A)\,d + (1-P(A))\,f} \tag{1}$$

**Example.** 1,000,000 events per day, 100 attacks, $d = 0.99$, $f = 0.01$.

1. Real alarms: $100 \times 0.99 = 99$.
2. False alarms: $999{,}900 \times 0.01 = 9{,}999$.
3. Precision: $99 / (99 + 9{,}999) =$ **0.98%**.

A detector that is "99% correct" gives about 100 false alarms for each real one. To reach a precision of 50%, $f$ must fall to about 0.01%. This is the *base-rate* problem (Axelsson, 2000).

**Consequence for RL.** Human attention is the scarce resource. "Which alert do we inspect?" is a bandit problem: each source of alerts is an action, and the reward is 1 if the alert was real.

## 3. A jammer that reacts

A node has 4 equal channels. A free channel delivers 90% of the messages, a jammed one 10%. The jammer blocks one channel per message. It decides **before** it sees your choice.

| Jammer | Rule |
|---|---|
| static | always channel 0 |
| follows | the channel you used last |
| learns | counts which channel you use after each channel, and blocks the most frequent successor |

**Measured:** share of delivered messages, 4,000 messages, mean of 50 runs (standard error at most 0.1 point).

| Your strategy | static | follows | learns | **Worst case** |
|---|---|---|---|---|
| fixed channel 0 | 10.1% | 10.1% | 10.1% | 10.1% |
| round robin 0, 1, 2, 3, 0, … | 70.0% | **90.0%** | 10.1% | 10.1% |
| ε-greedy, constant step | **89.0%** | 28.7% | 28.9% | 28.7% |
| Exp3 | 87.8% | 67.6% | 67.7% | 67.6% |
| uniform random | 70.1% | 70.2% | 70.1% | **70.1%** |

**What you see.** ε-greedy wins against nature (static), then collapses against an opponent that watches. Round robin is perfect against one jammer and useless against the next one. Random wins only the last column, but no jammer can make it worse.

### 3.1 Why random has the best guarantee

**Definition.** A *mixed strategy* chooses its action at random, with fixed probabilities.

**Statement 1.** Uniform random over $K$ channels gives the same result against every jammer of this game.

1. The jammer blocks some channel $j$ without seeing your choice.
2. You choose each channel with probability $1/K$, so you hit $j$ with probability $1/K$, whatever $j$ is.
3. Delivery rate:

$$\left(1 - \frac{1}{K}\right) \times 0.9 + \frac{1}{K} \times 0.1 \tag{2}$$

With $K = 4$: $0.675 + 0.025 =$ **0.70**. The measure gives 70.1%.

**Statement 2.** No strategy can guarantee more than 0.70. Imagine a jammer that also chooses at random. Then every strategy meets it with probability $1/4$ and gets 0.70 on average.

So 0.70 is the best guaranteed value of this game. Randomness is not only a way to explore: **against an adversary it is the defence**.

### 3.2 Exp3: learn, but stay unpredictable

Exp3 (Auer et al., 2002) keeps one weight per action and plays at random, in proportion to the weights. It learns that a channel is bad (87.8% against static) and never becomes predictable (67.6% in the worst case).

$$p_a = (1-\eta)\,\frac{w_a}{\sum_b w_b} + \frac{\eta}{K} \qquad\qquad w_a \leftarrow w_a \exp\!\left(\frac{\eta}{K} \cdot \frac{r}{p_a}\right) \tag{3}$$

- $w_a$: weight of action $a$, starts at 1. $p_a$: its probability. $\eta$ (eta): share of pure exploration, here 0.1.
- Only the weight of the action played is updated. Dividing $r$ by $p_a$ corrects for actions that are rarely played.

This threat is studied in practice: the attack of arXiv 2205.03915 uses a bandit to learn the channel-hopping pattern of its victim.

## 4. Poisoning: false feedback

**Definition.** *Poisoning* = the adversary changes the data from which the agent learns. It does not touch the agent itself.

The 4 channels of [01](../1-foundations/01-bandits.md) deliver 55%, 70%, 90% and 60%. The attacker hides a share $h$ of the acknowledgements of the best channel. The messages still arrive, but the node believes that they are lost.

**How much is enough?** The node sees $0.9\,(1-h)$ for the best channel. It leaves this channel when the value falls below the second best, 0.70:

$$0.9\,(1-h) < 0.7 \iff h > 1 - \frac{0.7}{0.9} = 0.222 \tag{4}$$

**Measured** (ε-greedy, $\varepsilon = 0.05$, step $1/n$, 4,000 messages, 100 runs):

| Hidden acknowledgements $h$ | Sent on the best channel | Really delivered |
|---|---|---|
| 0% | 94.0% | 88.3% |
| 10% | 89.0% | 87.2% |
| 20% | 55.3% | 80.2% |
| 25% | 27.2% | 74.5% |
| 30% | 12.0% | 71.2% |
| 50% | 1.8% | 68.8% |

The change is sharpest around 22%, as equation (4) predicts. Near the limit the two channels look almost equal, so luck decides.

**The general lesson.** Jun et al. (2018) study a stronger attacker, who can change the rewards freely. They prove that this attacker controls ε-greedy and UCB at a cost that grows only like the logarithm of time.

| Defence | What it stops | What it does not stop |
|---|---|---|
| authenticated acknowledgements (a key, a counter) | invented or replayed messages | messages that are blocked |
| compare the node's count with the server's signed count, once per day | hidden acknowledgements: the two counts differ | an attack shorter than a day |
| a floor on exploration | an agent locked for ever on a bad channel | the loss during the attack |
| an alarm when the reward of one action falls suddenly | fast attacks | slow ones |

## 5. When should you isolate a device?

This one needs states, because waiting changes the future. The model is invented, to show the method.

| Element | Choice |
|---|---|
| state | suspicion level 0 to 4, for example from failed logins |
| actions | *watch* (free) or *isolate* (costs 5, the device returns to level 0) |
| risk when you watch, per minute | 0, 0.002, 0.01, 0.05, 0.20 for levels 0 to 4 |
| compromise | costs the *damage*, then the device is cleaned and returns to level 0 |
| otherwise | level +1 with probability 0.3, −1 with 0.5, unchanged with 0.2, limited to 0 … 4 |
| $\gamma$ | 0.99 per minute |

The model is known and small, so use value iteration ([03b](../1-foundations/03b-dynamic-programming.md)), not learning.

| Damage | Isolate at levels | $V$(level 0) |
|---|---|---|
| 20 | 4 | −14.99 |
| 100 | 3, 4 | −31.11 |
| 1,000 | 2, 3, 4 | −87.09 |

The best policy is a **threshold**, and the threshold falls when the damage grows. You can explain this policy to a manager in one sentence, and check it by hand.

**When do you need Q-learning here?** When the risks and the transitions are unknown. Then learn in a simulator. You cannot let real devices be compromised to collect data.

## 6. Attacks on the learning agent itself

An RL agent is also software that somebody can attack.

| Target | Attack | Defence |
|---|---|---|
| observation | a small change of the input changes the action (Huang et al., 2017, on Atari policies) | range checks, two different sensors |
| reward | section 4 | authentication, independent count |
| transition | the adversary changes its method after your training | test against adversaries that you did **not** train on |
| policy file | replace the file on the device | signature ([17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md), section 9) |
| action | a dangerous but "legal" command | shield ([19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md), section 2) |

**Rule.** Never let a learning agent take an irreversible security action alone. It proposes, and a simple rule or a human decides. This is the principle of [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md), section 1.

## 7. Simulators

| Simulator | What it contains | Note |
|---|---|---|
| [CyberBattleSim](https://github.com/microsoft/CyberBattleSim) (Microsoft, MIT licence) | an abstract company network; the trained agent is the attacker, with a basic defender; a tabular Q-learning notebook | abstract on purpose: its authors say that it cannot be applied directly to real systems |
| [CybORG](https://github.com/cage-challenge/CybORG) (CAGE challenges) | simulated networks for attack and defence agents | public defence competitions use it |

Their README files were read on 17 Dec 2026. They were not installed or tested. Start with sections 3 to 5: they need numpy only.

## 8. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | equation (1) as a function | 0.98% with the numbers of section 2 |
| 2 | the static jammer against fixed, round robin, random | 10%, 70%, 70% |
| 3 | the jammer that follows, then the one that learns | the table of section 3, within 1 point |
| 4 | **your own strategy**: try to beat 67.6% in the worst case and keep more than 80% against static | the guarantee cannot pass 70%; write your idea before you run it |
| 5 | **your own jammer**, against your strategy of step 4 | does your worst case survive? |
| 6 | hidden acknowledgements | the change near 22% |
| 7 | value iteration for section 5 | the three thresholds |

Steps 4 and 5 are the important ones. Playing both sides shows you weaknesses that you cannot see from one side.

## 9. Exercises

1. 500,000 events, 50 attacks, $d = 0.9$, $f = 0.001$. Precision?
2. Uniform random over 8 channels, one jammed, rates 0.9 and 0.1. Delivery rate?
3. The best channel delivers 80% and the second 60%. Which share of hidden acknowledgements makes the node leave the best channel?
4. Why is a policy with a small $\varepsilon$ weak against the jammer that follows?
5. Your agent is trained against one jammer and tested against the same one. What is missing?

<details><summary>Answers</summary>

1. Real alarms: 45. False alarms: $499{,}950 \times 0.001 \approx 500$. Precision: $45/545 \approx 8.3\%$.
2. $\frac{7}{8} \times 0.9 + \frac{1}{8} \times 0.1 = 0.80$.
3. More than $1 - 0.6/0.8 = 25\%$.
4. It repeats its last action most of the time, so the last channel predicts the next one.
5. A test against adversaries that it has never seen. Report the worst case, not only the average.
</details>

## Recap

- An adversary reacts. Judge a policy by its worst case.
- Rare attacks + a few false alarms = most alarms are false.
- Predictable = exploitable. A mixed strategy gives a guarantee.
- The reward channel is an attack surface.
- Small known model: compute the threshold. Unknown model: learn in a simulator.

**Sources:** [Axelsson, 2000, *The Base-Rate Fallacy and the Difficulty of Intrusion Detection*](https://doi.org/10.1145/357830.357849) · [Auer et al., 2002, *The Nonstochastic Multiarmed Bandit Problem*](https://doi.org/10.1137/S0097539701398375) · [Jun et al., 2018, *Adversarial Attacks on Stochastic Bandits*](https://arxiv.org/abs/1810.12188) · [Huang et al., 2017, *Adversarial Attacks on Neural Network Policies*](https://arxiv.org/abs/1702.02284) · [attack on channel hopping, 2022](https://arxiv.org/abs/2205.03915) · [Nguyen & Reddi, *Deep RL for Cyber Security*, survey](https://arxiv.org/abs/1906.05799). These were checked through search summaries and abstracts, not read in full: open them before you cite them. Results: own simulations, `archive/course-code/cyber.py`.

**Next:** [22 — From the course to your own projects](22-from-course-to-projects.md)
