# 01 — Bandits: learning with a single situation

> **Question:** how do you find the best action when you can only try and observe?
> **You need:** [00](00-gymnasium.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 3, 5, 6 and 8.
> **New words in this chapter:** action value, estimate, step size, exploration, ε-greedy, optimistic start, bias, variance.

## 1. The problem

**Definition.** A *multi-armed bandit* is a problem with several actions, a random reward for each action, and **no state**: the situation is always the same.

**Running example.** A radio node can send on 4 channels. A channel gives reward 1 if the message arrives and 0 if it is lost.

| Action (channel) | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| true delivery rate, **unknown to the node** | 0.55 | 0.70 | 0.90 | 0.60 |

The *value* of an action is its expected reward:

$$q(a) = \mathbb{E}[\,r \mid a\,] \tag{1}$$

- $a$: the action. $r$: the reward. $\mathbb{E}[\cdot]$: the average over very many tries.
- $q(a)$: the true value. $Q(a)$, with a capital letter: the **estimate** that the agent stores.

Here $q(2) = 0.90$ is the largest, so channel 2 is the best action. The agent must discover this.

## 2. Estimate a value by averaging

After $n$ tries of one action, with rewards $r_1, \dots, r_n$:

$$Q_n = \frac{1}{n}\sum_{i=1}^{n} r_i \tag{2}$$

You do not need to store the old rewards. **Derivation:**

1. Separate the last reward: $Q_n = \frac{1}{n}\left(r_n + \sum_{i=1}^{n-1} r_i\right)$.
2. The old sum is $(n-1)\,Q_{n-1}$, by equation (2) with $n-1$ tries.
3. So $Q_n = \frac{1}{n}\left(r_n + n\,Q_{n-1} - Q_{n-1}\right)$.
4. Simplify:

$$Q_n = Q_{n-1} + \frac{1}{n}\left(r_n - Q_{n-1}\right) \tag{3}$$

**Example.** The average of 4 rewards is 4. The 5th reward is 9: $4 + \frac{1}{5}(9 - 4) =$ **5**. Check: $(4 \times 4 + 9)/5 = 5$.

Equation (3) has the shape used by every algorithm of this course:

$$\text{new} = \text{old} + \text{step} \times (\text{target} - \text{old}) \tag{4}$$

Here the target is the reward $r_n$. Later chapters change only the target.

## 3. Constant step size

Replace $1/n$ by a constant $\alpha$ between 0 and 1:

$$Q_n = Q_{n-1} + \alpha\,(r_n - Q_{n-1}) = (1-\alpha)\,Q_{n-1} + \alpha\,r_n \tag{5}$$

- $\alpha$ (alpha): the step size, or learning rate.

Apply (5) again and again to see the weight of each reward:

$$Q_n = (1-\alpha)^n\,Q_0 + \sum_{i=1}^{n} \alpha\,(1-\alpha)^{\,n-i}\, r_i \tag{6}$$

An old reward has a weight that shrinks by $(1-\alpha)$ at each new try. The agent remembers about $1/\alpha$ tries.

**Example.** $Q_0 = 0$, $\alpha = 0.1$, rewards 1 then 0: $Q_1 = 0.1$, then $Q_2 = 0.9 \times 0.1 + 0 =$ **0.09**.

| Step | Forgets? | Use it when |
|---|---|---|
| $1/n$ | never | the world does not change |
| constant $\alpha$ | yes, after about $1/\alpha$ tries | the world, or the agent's own behaviour, changes |

## 4. Exploration

**The trap of always taking the best estimate.** Start with $Q = 0$ everywhere. Channel 0 works at the first try, so $Q(0) > 0$. The other estimates stay at 0. The agent uses channel 0 for ever and never discovers channel 2.

**Definition.** *Exploit* = take the action with the largest estimate, called the *greedy* action. *Explore* = take another action to learn about it.

**ε-greedy rule.** With probability $\varepsilon$ (epsilon), take a random action. Otherwise take the greedy action.

```mermaid
flowchart TD
    R["draw u between 0 and 1"] --> Q{"u < ε ?"}
    Q -- yes --> X["explore: random action"]
    Q -- no --> B["find the largest Q"]
    B --> K{"several equal?"}
    K -- yes --> C["pick one of them at random"]
    K -- no --> G["take it"]
```

**Example.** $\varepsilon = 0.1$ and 3 actions. The greedy action is chosen with probability $0.9 + 0.1/3 =$ **0.933**, because a random pick can also land on it.

**Trap.** `np.argmax` on equal values always returns the first index. Break ties at random.

**UCB rule (another way to explore).** Add a bonus to actions that were rarely tried:

$$\text{score}(a) = Q(a) + \sqrt{\frac{2 \ln t}{n_a}} \tag{7}$$

- $t$: total number of tries. $n_a$: tries of action $a$. $\ln$: natural logarithm.

**Example.** $t = 100$. Channel A: $Q = 0.8$, $n = 80$, score $0.8 + 0.34 = 1.14$. Channel B: $Q = 0.5$, $n = 5$, score $0.5 + 1.36 =$ **1.86**. UCB tries B, because B is still poorly known.

## 5. Optimistic start

**Statement.** If the starting estimates are higher than every true value, a greedy agent explores by itself.

**Why.** A tried action gives less than expected, so its estimate falls. An untried action keeps its high estimate, so it becomes the greedy one.

**Example.** Start at $Q = 1$, $\alpha = 0.1$. Channel 0 fails: $Q(0) = 1 + 0.1 \times (0 - 1) = 0.9$. The other channels are still at 1, so one of them is tried next.

MountainCar uses the same effect: all its true values are negative, so a table of zeros is optimistic ([06](06-sarsa-q-learning.md), section 6).

## 6. Bias and variance of an estimate

Two different ways to be wrong.

$$\text{bias} = \mathbb{E}[Q] - q \qquad\qquad \text{variance} = \mathbb{E}\big[(Q - \mathbb{E}[Q])^2\big] \tag{8}$$

- **Bias:** the error that remains after you average many estimates. You are wrong in the same direction.
- **Variance:** how much one estimate moves from one experiment to the next.

**Example.** The true value is −50. Two methods give three estimates each:

| Method | Estimates | Average | Bias | Spread |
|---|---|---|---|---|
| X | −30, −50, −70 | −50 | **0** | large |
| Y | −41, −40, −39 | −40 | **+10** | small |

X is right on average, but one estimate alone can be very wrong. Y is stable, and always wrong in the same direction.

**Rule.** More data reduces variance. More data does not remove a bias that comes from the method itself.

**In this chapter.** The starting value $Q_0$ creates a bias. With the step $1/n$ it disappears at the first try, because $Q_1 = Q_0 + 1 \times (r_1 - Q_0) = r_1$. With a constant $\alpha$ it has the weight $(1-\alpha)^n$ of equation (6): it shrinks, but never reaches exactly 0.

**Same word, other meaning.** The "bias" of a neuron ([0c](../0-prerequisites/0c-maths-for-neural-networks.md), section 5) is a constant added to a sum. It is not an error.

## 7. Reference results

The 4 channels of section 1, 2,000 messages, $\varepsilon = 0.05$, constant step 0.05, random tie-break, mean of 200 runs. The best possible rate is 90%.

| Strategy | Messages delivered | Spread between runs (std) |
|---|---|---|
| random | 68.7% | 1.1 |
| ε-greedy, step $1/n$ | 87.8% | 1.6 |
| UCB | 85.5% | 0.8 |
| ε-greedy, constant step, start at 0 | 78.6% | **8.6** |
| ε-greedy, constant step, start at 1 | **87.9%** | 0.8 |

Starting at 0, many runs stay for a long time on the first channel that works. The result then depends on luck, which is the large spread. Starting at 1 forces a test of every channel.

What happens when somebody jams the best channel is in [18](../4-embedded-iot-robotics/18-rl-for-iot.md), section 4. That page uses a plain `argmax` without random tie-break, so its "start at 0" result is lower (71.9%).

## 8. Where you will use it

| Field | Actions | Reward |
|---|---|---|
| IoT | radio channel, data rate | message received |
| robotics | one of several grasps | object lifted |
| cybersecurity (defence) | which log source to inspect next | real alert found |

In the third line an attacker can react and change the rewards. Then a constant step is safer than $1/n$.

## 9. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | a function that returns 1 or 0 for a channel | 10,000 tries of channel 2 give about 0.90 |
| 2 | equation (3) | the same result as the mean of the stored rewards |
| 3 | ε-greedy with random tie-break | all values equal: each action about 1/4 of the time |
| 4 | the constant step, start at 0, then at 1 | section 7, within about 2 points over 200 runs |

## 10. Exercises

1. $Q = 0.6$ after 3 tries. The 4th reward is 1. New $Q$ with the step $1/n$?
2. The same with $\alpha = 0.5$.
3. $\varepsilon = 0.2$ and 4 actions. Probability of the greedy action?
4. Estimates −8, −12, −10. The true value is −15. Bias?
5. With $\alpha = 0.01$, about how many tries does the agent remember?

<details><summary>Answers</summary>

1. $0.6 + 0.25 \times 0.4 = 0.7$.
2. $0.6 + 0.5 \times 0.4 = 0.8$.
3. $0.8 + 0.2/4 = 0.85$.
4. Average −10, so the bias is $-10 - (-15) = +5$: too optimistic.
5. About 100.
</details>

## Recap

- Value = expected reward. Estimate = what the agent stores.
- new = old + step × (target − old).
- $1/n$ never forgets. A constant $\alpha$ remembers about $1/\alpha$ tries.
- Without exploration, the agent stays on the first action that works.
- Bias = wrong on average. Variance = different each time.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), chapter 2 · results measured with `archive/course-code/bandit.py`

**Next:** [02 — States, the Markov property and the MDP](02-states-markov-mdp.md)
