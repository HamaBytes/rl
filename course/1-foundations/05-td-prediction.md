# 05 — TD prediction: learn a value at every step

> **Question:** how do you learn the value of a state without a model and without waiting for the end of the episode?
> **You need:** [01](01-bandits.md) (step size, bias, variance), [02](02-states-markov-mdp.md) (Markov), [03](03-values-bellman.md) (value). Useful but not required: [03b](03b-dynamic-programming.md), [04](04-monte-carlo.md).
> **New words in this chapter:** target, TD error, TD(0). *Bootstrapping* is defined in 03b and repeated here.

The policy is **fixed** in this chapter. You only measure how good it is. Changing the policy comes in [06](06-sarsa-q-learning.md).

## 1. The idea

You drive home and you predict 60 minutes. After 10 minutes you meet a traffic jam, and the GPS now says "70 minutes left".

- **Wait for the end (Monte Carlo):** you correct your prediction when you are home, with the real time.
- **Correct now (TD):** your new prediction is $10 + 70 = 80$ minutes. The 10 is real. The 70 is still a guess, but a fresher one.

**Definition.** *Bootstrapping* = building the target with your own estimate of the next state. A guess corrects another guess.

**Definition.** *Temporal difference* (TD) learning = learning from the difference between two guesses of the same quantity, made one step apart.

## 2. The update

**Derivation.**

1. Bellman expectation equation ([03](03-values-bellman.md), equation 2), written as an average: $V^\pi(s) = \mathbb{E}_\pi[\,r + \gamma V^\pi(s') \mid s\,]$.
2. You do not know the probabilities. Replace the average by **one real step**: you observe $r$ and $s'$.
3. You do not know $V^\pi(s')$. Replace it by your current estimate $V(s')$. This is the bootstrap.
4. The *target* is therefore $r + \gamma V(s')$.
5. Put it in "new = old + step × (target − old)" ([01](01-bandits.md), equation 4):

$$V(s) \leftarrow V(s) + \alpha\,\big[\,r + \gamma\,V(s') - V(s)\,\big] \tag{1}$$

This algorithm is called **TD(0)**.

| | Target | Real part | Guessed part |
|---|---|---|---|
| Monte Carlo | $r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$ | everything | nothing |
| TD(0) | $r_1 + \gamma V(s')$ | $r_1$ | $V(s')$ |

## 3. The TD error

$$\delta = r + \gamma\,V(s') - V(s) \tag{2}$$

- $\delta$ (delta): target − old guess. It measures **surprise**.

| $\delta$ | Meaning | $V(s)$ |
|---|---|---|
| $\delta > 0$ | better than expected | goes up |
| $\delta < 0$ | worse than expected | goes down |
| $\delta = 0$ | as expected | does not move |

**Example.** $V(s) = -20$, $r = -1$, $\alpha = 0.1$, $\gamma = 0.99$.

| | Good landing, $V(s') = -15$ | Bad landing, $V(s') = -25$ |
|---|---|---|
| target | $-1 + 0.99 \times (-15) = -15.85$ | $-1 + 0.99 \times (-25) = -25.75$ |
| $\delta$ | $-15.85 + 20 =$ **+4.15** | $-25.75 + 20 =$ **−5.75** |
| new $V(s)$ | $-20 + 0.1 \times 4.15 =$ **−19.585** | $-20 - 0.1 \times 5.75 =$ **−20.575** |

**Two traps**

1. $\delta$ is not the reward. Above, $r = -1$ in both columns, but $\delta$ changes sign.
2. A small $\delta$ does not prove that $V$ is right. The target is also a guess, and two guesses can agree and be wrong.

## 4. When do you cut the future?

| End of the step | Target | Why |
|---|---|---|
| normal step | $r + \gamma V(s')$ | the future exists |
| `terminated` (flag reached) | $r$ | nothing follows: the future is exactly 0 |
| `truncated` (200 steps) | $r + \gamma V(s')$ | only the clock stopped; the car still had a future |

**Rule.** Cut the future only when `terminated` (Pardo et al., 2018).

**Exception.** If the time limit *is* the task ("best score in 60 s"), treat it as a real end and add the remaining time to the state. This is the other case of the same paper.

## 5. Watch the information travel

Three states in a line: A → B → C → goal. Each step costs −1, $\gamma = 1$, $\alpha = 1$. The true values are −3, −2, −1. The table starts at 0, and each pass updates A, then B, then C.

| After | $V(A)$ | $V(B)$ | $V(C)$ |
|---|---|---|---|
| start | 0 | 0 | 0 |
| pass 1 | −1 + 0 = −1 | −1 + 0 = −1 | **−1** (then the goal) |
| pass 2 | −1 + (−1) = −2 | −1 + (−1) = **−2** | −1 |
| pass 3 | −1 + (−2) = **−3** | −2 | −1 |

C is correct first, because the goal follows it and nothing must be guessed. Then the truth moves **back**, one state per pass.

This is why MountainCar stays flat for a long time: the good news about the flag must travel back through many states.

## 6. Monte Carlo or TD: bias against variance

| | Monte Carlo | TD |
|---|---|---|
| updates | at the end of the episode | at every step |
| bias ([01](01-bandits.md), section 6) | none (first-visit) | yes, while $V(s')$ is wrong |
| variance | high: all the random steps of an episode | low: one random step |
| tasks that never end | no | yes |
| non-Markov states | suffers less | suffers more (section 7) |

**Example of bias.** In section 5, the first target of A was −1 and the truth is −3: an error of +2. After pass 2 it was +1, and after pass 3 it was 0. With a table, Markov states and correct step sizes, this bias disappears.

**Between the two.** An *n-step* target uses $n$ real rewards, then one guess. Its bias and its variance are intermediate.

## 7. When the state is not Markov

Now you can connect the ideas of [02](02-states-markov-mdp.md) and of this chapter.

**Example.** Two different situations share one line of the table. The first is really worth −50 and the second −10, and both come equally often. The stored value moves around $(-50 - 10)/2 =$ **−30**. It is wrong for both.

A state $p$ always leads to the second situation, with $r = -1$ and $\gamma = 1$. Its true value is $-1 + (-10) = -11$.

- **TD** reads the table: $-1 + (-30) =$ **−31**. The error of 20 has been copied.
- **Monte Carlo** uses the real rest of the episode: **−11**. Nothing is copied.

```mermaid
flowchart TD
    N["The state is not Markov"] --> W["its value is an average:<br/>wrong for each situation"]
    W --> B["Bootstrapping copies this value<br/>into the previous states"]
    B --> S["The bias spreads<br/>through the table"]
```

**Rule.** Bootstrapping trusts the state. The less Markov the state, the more dangerous this trust. More episodes do not repair it; a better state does.

In practice "almost Markov" is often good enough. Q-learning on a grid has no guarantee, but it can still find a good policy. Say this in your report.

## 8. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | equation (1) as a function | the two columns of section 3 |
| 2 | the same with a `terminated` flag | $V = -10$, $r = -1$, $\alpha = 0.5$ → −5.5 |
| 3 | the line A → B → C | the table of section 5, pass after pass |
| 4 | the same with $\alpha = 0.5$ | the values approach −3, −2, −1 more slowly |

**Trap: one word, two meanings.** The "bootstrap interval" of [07](07-evaluation.md) is a statistical tool that redraws your scores at random. It has nothing to do with the bootstrapping of this page.

## 9. Exercises

1. $r = -1$, $\gamma = 0.9$, $V(s') = -20$. Compute the TD target. Which part is a guess?
2. The same transition ends with `terminated`. Target?
3. And with `truncated`?
4. You double the number of episodes, but two situations share one state. Which error stays?
5. Why can TD learn on a solar node that never stops, and Monte Carlo cannot?

<details><summary>Answers</summary>

1. $-1 + 0.9 \times (-20) = -19$. The −18 is a guess.
2. −1: nothing follows.
3. −19: the state still had a future.
4. The bias that comes from the shared state.
5. TD updates at every step. Monte Carlo needs the end of the episode to know the return.
</details>

## Recap

- TD(0): $V(s) \leftarrow V(s) + \alpha\,\delta$, with $\delta = r + \gamma V(s') - V(s)$.
- Bootstrapping = a guess corrects a guess. Never after `terminated`.
- Monte Carlo: no bias, high variance. TD: some bias, low variance.
- Non-Markov state + bootstrapping = the bias spreads.

**Sources:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), sections 6.1 and 6.2 (the driving example is adapted from Example 6.1) · [Pardo et al., 2018, *Time Limits in RL*](https://proceedings.mlr.press/v80/pardo18a.html)

**Next:** [06 — SARSA and Q-learning](06-sarsa-q-learning.md)
