# 03 — Values and Bellman equations

> **Question:** what does "a good state" mean, and how do you compute it?
> **You need:** [02](02-states-markov-mdp.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 5 and 7.
> **New words in this chapter:** policy, state value, action value, optimal value, Bellman equation.

## 1. Policy and values

**Definition.** A *policy* $\pi(a \mid s)$ gives the probability of each action in state $s$. It is the behaviour of the agent.

| Symbol | Name | Question it answers |
|---|---|---|
| $V^\pi(s)$ | state value | how good is $s$, if I follow $\pi$? |
| $Q^\pi(s,a)$ | action value | how good is it to do $a$ in $s$, then follow $\pi$? |
| $V^*(s)$, $Q^*(s,a)$ | optimal values | the same, with the best possible policy |

Both are expected returns ($G_t$ is defined in [02](02-states-markov-mdp.md), section 5):

$$V^\pi(s) = \mathbb{E}_\pi[\,G_t \mid s_t = s\,] \qquad Q^\pi(s,a) = \mathbb{E}_\pi[\,G_t \mid s_t = s,\, a_t = a\,] \tag{1}$$

- $\mathbb{E}_\pi$: average over the randomness of the world and of the policy $\pi$.

**Reward or value?** The reward says what is good **now**. The value says what is good **in the long run**. A square with reward 0 next to the goal has a high value.

**MountainCar.** A policy that reaches the flag in 100 steps from $s$ gives $V(s) = -63.4$ with $\gamma = 0.99$ ([02](02-states-markov-mdp.md), table of section 6).

## 2. The idea of the Bellman equation

**Statement.** The value of a place = what you get now + the discounted value of the place where you land.

**With coins.** You pay 2 to enter a room. Then you get 10 half of the time and 0 the other half. The entrance is worth $-2 + (0.5 \times 10 + 0.5 \times 0) =$ **3**. A Bellman equation is this calculation, repeated for every room.

```mermaid
flowchart TD
    s(("state s")) -->|"policy π chooses"| a1["action a1"]
    s --> a2["action a2"]
    a1 -->|"probability 0.8"| s1(("s'1"))
    a1 -->|"probability 0.2"| s2(("s'2"))
    a2 --> s3(("s'3"))
    s1 -.->|"r + γV(s'1)"| a1
    s2 -.->|"r + γV(s'2)"| a1
```

Solid arrows: the world moves forward. Dotted arrows: the value flows **backward**.

## 3. Bellman expectation equation

**Derivation.**

1. Start from the definition: $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$.
2. Use $G_t = r_{t+1} + \gamma G_{t+1}$: $V^\pi(s) = \mathbb{E}_\pi[r_{t+1} + \gamma G_{t+1} \mid s_t = s]$.
3. Write the average over the actions, then over the landing places:
   $V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a)\,\big[R + \gamma\, \mathbb{E}_\pi[G_{t+1} \mid s_t = s, a_t = a, s_{t+1} = s']\big]$.
4. **Markov property:** once you know $s'$, the past ($s$ and $a$) adds nothing. So the last average is $\mathbb{E}_\pi[G_{t+1} \mid s_{t+1} = s'] = V^\pi(s')$.
5. Result:

$$V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a)\,\big[R + \gamma\, V^\pi(s')\big] \tag{2}$$

**Read it from right to left:**

1. $R + \gamma V^\pi(s')$: what I get now, plus the discounted value of the place where I land.
2. $\sum_{s'} P(s' \mid s,a)$: I do not know where I land, so I average over the places.
3. $\sum_a \pi(a \mid s)$: I do not always take the same action, so I average over the actions.

**Where Markov matters.** Step 4 is false for a non-Markov state. Then one number $V(s')$ stands for several different futures.

## 4. Action values and the optimal equation

If the action $a$ is already chosen, the average over actions disappears:

$$Q^\pi(s,a) = \sum_{s'} P(s' \mid s,a)\,\big[R + \gamma\, V^\pi(s')\big] \qquad V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s,a) \tag{3}$$

The best policy takes the best action, so $V^*(s') = \max_{a'} Q^*(s',a')$. Put this in (3):

$$Q^*(s,a) = \sum_{s'} P(s' \mid s,a)\,\big[R + \gamma \max_{a'} Q^*(s',a')\big] \tag{4}$$

| Equation | Over the next actions it takes |
|---|---|
| (2), expectation | the **average** of your policy |
| (4), optimality | the **maximum** |

**Example of (3).** Action $a$ lands in $s_1$ with probability 0.8 (reward 0, $V = 1$) and in $s_2$ with probability 0.2 (reward −1, $V = 0$). $\gamma = 0.9$.

1. Branch $s_1$: $0.8 \times (0 + 0.9 \times 1) = 0.72$
2. Branch $s_2$: $0.2 \times (-1 + 0.9 \times 0) = -0.20$
3. $Q(s,a) = 0.72 - 0.20 =$ **0.52**

## 5. From values to actions

**Rule.** If you know $Q^*$, the problem is solved: $\pi^*(s) = \arg\max_a Q^*(s,a)$.

With $V^*$ alone you also need $P$ and $R$, to look one step ahead with equation (3). This is why the learning algorithms of [06](06-sarsa-q-learning.md) store $Q$ and not $V$.

## 6. Three ways to solve the equation

```mermaid
flowchart TD
    B["Bellman equation"] --> Q{"Do you know P and R?"}
    Q -- yes --> DP["Compute it directly<br/>03b Dynamic programming"]
    Q -- no --> S["Replace the average by real samples"]
    S --> MC["Wait for the full return<br/>04 Monte Carlo"]
    S --> TD["Use one step and a guess<br/>05 TD, 06 SARSA and Q-learning"]
```

## 7. Traps

| Trap | Correction |
|---|---|
| "Q-values are probabilities" (written in the paper) | they are expected returns; they can be −63 |
| giving the goal a value and also a reward | reward the transition into the goal; a terminal state has value 0 |

## 8. Exercises

1. $\pi$ picks right with 0.7 and down with 0.3. $Q(\text{right}) = 0.6$, $Q(\text{down}) = 0.2$. Compute $V(s)$.
2. In state $s$, `a1` gives 1 and ends. `a2` gives 0 and goes to $s_2$ with $V^*(s_2) = 2$. For which $\gamma$ is `a2` better?
3. In which step of the derivation do you use the Markov property?
4. What do you need to act optimally from $Q^*$? From $V^*$?

<details><summary>Answers</summary>

1. $0.7 \times 0.6 + 0.3 \times 0.2 = 0.48$.
2. $2\gamma > 1$, so $\gamma > 0.5$.
3. Step 4: the expected return after $s'$ does not depend on how you arrived in $s'$.
4. From $Q^*$: only the argmax. From $V^*$: also the model $P$, $R$, for a one-step lookahead.
</details>

## Recap

- Policy = behaviour. Value = expected return.
- Value now = reward + $\gamma$ × value of the next state, averaged.
- Expectation averages over the policy. Optimality takes the max.
- Best action = argmax of $Q^*$.

**Source:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), sections 3.5 and 3.6

**Next:** [03b — Dynamic programming](03b-dynamic-programming.md) · project track: [05 — TD prediction](05-td-prediction.md)
