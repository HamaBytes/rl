# 05b — Three key ideas: non-Markov states, bootstrapping, bias

> **Question:** what do "the state is not Markov", "the method bootstraps" and "the estimate is biased" mean, and how are they connected?
> **You need:** section 2: [01](01-mdp-bellman.md). Sections 3 to 5: [04](04-q-learning.md). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), sections 5, 6 and 8.

## 1. The three ideas in one line each

| Idea | It is about | In one line |
|---|---|---|
| **not Markov** | the state you give to the agent | the state hides something that changes the future |
| **bootstrapping** | how you build the target | you use your own guess to correct another guess |
| **bias** | the error of an estimate | you are wrong in the same direction on average |

## 2. A state that is not Markov

### 2.1 The idea

**Definition.** A state is Markov if it contains everything from the past that helps to predict the future.

**The test question.** "If somebody tells me more about the past, can I predict better?" If yes, the state is **not** Markov.

**Intuition.** You see one photo of a ball in the air. Is it going up or down? The photo cannot tell you. A second photo, taken just before, would help. So one photo is not a Markov state. Position **and** velocity are enough.

**Random does not mean "not Markov".** A dice game is random, but past throws do not help you to predict the next one. It is Markov.

### 2.2 Why the MountainCar grid is not Markov

The real state (x, v) is Markov. The **cell number** is not: it hides where you are inside the cell.

**Example.** 12 × 12 grid. Two cars are in the same cell (position cell 4, velocity cell 6). Both push right.

| | Car A | Car B |
|---|---|---|
| real state | x = −0.59, v = 0.001 | x = −0.46, v = 0.011 |
| what the agent sees | cell (4, 6) | cell (4, 6) |
| after one push | x = −0.5875 | x = −0.4485 |
| next position cell | **4** | **5** |

**Read it:** same cell, same action, different futures. The previous cell gives a clue: a car that just came from cell 3 is probably near the left edge. The past helps, so the cell is not Markov.

```mermaid
flowchart LR
    A["Car A<br/>x = −0.59"] --> C["same cell (4, 6)<br/>one line in the table"]
    B["Car B<br/>x = −0.46"] --> C
    C -->|"A, push right"| D["position cell 4"]
    C -->|"B, push right"| E["position cell 5"]
```

### 2.3 What goes wrong

The table has **one** number for the cell. Suppose car A is really worth −50 and car B −10, and both come equally often. The table moves around (−50 − 10) / 2 = **−30**. That is wrong for both.

| Consequence | What you see |
|---|---|
| values are averages of different situations | Q never matches the true value |
| the best action can differ inside one cell | the policy is wrong for some of the cars |
| the convergence guarantee to Q\* is lost ([05](05-td-control.md), section 6) | curves that do not settle |

### 2.4 How to repair it

| Hidden information | Repair |
|---|---|
| velocity | add it, or keep the last two positions |
| position inside the cell | smaller cells, or tile coding ([08](../2-mountaincar-paper/08-discretization-tile-coding.md)) |
| commands still waiting (delay) | add them, or predict the state ([16](../4-embedded-iot-robotics/16-control-and-rl.md), section 5) |
| load, friction, weather | add a sensor, or a short history |

**Rule 1.** "Almost Markov" is often good enough. Q-learning on a grid has no guarantee, but it can still find a good policy. Say this in your report.

## 3. Bootstrapping

### 3.1 The idea

**Definition.** Bootstrapping = the target contains your own estimate of the next state.

**Intuition.** You drive home and you predict 60 minutes. After 10 minutes you meet a traffic jam, and the GPS now says "70 minutes left".

- **Without bootstrapping:** you wait until you are home, then you correct your prediction with the real time.
- **With bootstrapping:** you correct it immediately: 10 + 70 = 80 minutes. The 10 is real. The 70 is still a guess, but a fresher one.

```
Monte Carlo target = r1 + γ·r2 + γ²·r3 + …      only real rewards
TD target          = r1 + γ·V(s')               one real reward + one guess
                          └─────┘ this part is the bootstrap
```

### 3.2 Watch the information travel

Three states in a line: A → B → C → goal. Each step costs −1. γ = 1 and α = 1. The true values are −3, −2, −1. The table starts at 0, and each pass updates A, then B, then C.

| After | V(A) | V(B) | V(C) |
|---|---|---|---|
| start | 0 | 0 | 0 |
| pass 1 | −1 + 0 = −1 | −1 + 0 = −1 | −1 + 0 = **−1** |
| pass 2 | −1 + (−1) = −2 | −1 + (−1) = **−2** | −1 |
| pass 3 | −1 + (−2) = **−3** | −2 | −1 |

**Read it:** C is correct first, because the goal follows it and nothing must be guessed there. Then the truth moves **back**, one state per pass.

This is why MountainCar stays flat for a long time. The good news about the flag must travel back through many cells.

### 3.3 When do you bootstrap?

| Situation | Bootstrap? | Why |
|---|---|---|
| normal step | yes | the future exists |
| `terminated` (flag) | **no** | nothing follows: the future is exactly 0 |
| `truncated` (200 steps) | **yes** | only the clock stopped; the car still had a future |

| Method | Bootstraps? |
|---|---|
| Monte Carlo, REINFORCE | no |
| dynamic programming, TD, SARSA, Q-learning, DQN | yes |
| n-step, PPO with GAE | partly: some real rewards, then a guess |

**Trap: one word, two meanings.** In [06](06-evaluation.md), the "bootstrap interval" is a statistical tool: you redraw your scores at random. It has nothing to do with the bootstrapping of this page.

## 4. Bias

### 4.1 The idea

**Definition.** Bias = (average of your estimates) − (true value).

**Example.** The true value is −50. Two methods give three estimates each:

| Method | Estimates | Average | Bias | Spread |
|---|---|---|---|---|
| X | −30, −50, −70 | −50 | **0** | large |
| Y | −41, −40, −39 | −40 | **+10** | small |

**Read it:** X is right on average, but one estimate alone can be very wrong. Y is stable, and always wrong in the same direction.

**Rule 2.** More data reduces variance. More data does **not** remove a bias that comes from the method itself.

### 4.2 Where bias comes from in RL

| Source | Why | Does it disappear? |
|---|---|---|
| **bootstrapping** | the guess V(s') is wrong at the start | yes, with a table, Markov states and correct step sizes |
| **starting values** | zeros are too optimistic in MountainCar | yes, after enough visits to each cell |
| **max** (*maximization bias*) | the max picks the luckiest guess ([05](05-td-control.md), section 5) | it shrinks as the guesses get better; Double Q-learning reduces it |
| **coarse cells** | one number for several situations | **no**: change the grid |

In section 3.2, the first target for A was −1 and the truth is −3. The bias was +2. After pass 2 it was +1, and after pass 3 it was 0.

**Trap: another word with two meanings.** The "bias" of a neuron ([0c](../0-prerequisites/0c-maths-for-neural-networks.md), section 5) is a constant that you add to a sum. It is not an error.

### 4.3 Why accept bias?

Because the alternative is noise. Monte Carlo adds up all the random events of a whole episode. TD contains only one random step.

| | Bias | Variance |
|---|---|---|
| Monte Carlo | none (first-visit) | high |
| n-step | medium | medium |
| one-step TD | high at the start | low |

## 5. How the three ideas connect

```mermaid
flowchart TD
    N["The cell is not Markov"] --> W["its value is an average:<br/>wrong for each car"]
    W --> B["Bootstrapping copies this value<br/>into the neighbours' targets"]
    B --> S["The bias spreads<br/>through the table"]
    S --> F["Repairs: finer cells, tile coding,<br/>or n-step targets"]
```

**Example.** The cell of section 2.3 has the value −30. Car B is really worth −10. A state just before car B should be worth −1 + (−10) = −11 (γ = 1).

- **TD** reads the table: −1 + (−30) = **−31**. The error of 20 has been copied.
- **Monte Carlo** uses the real rest of the episode: **−11**. No copy.

**Rule 3.** Bootstrapping trusts the state. The less Markov the state, the more dangerous the trust. This is why Monte Carlo suffers less from bad states.

## 6. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | the A → B → C line of section 3.2 | the same table, pass after pass |
| 2 | the same with α = 0.5 | the values approach −3, −2, −1 more slowly |
| 3 | the two cars of section 2.2 | same starting cell, different next cell |
| 4 | a Markov test on your grid: for one cell and one action, group the next cells by the **previous** cell | if the groups differ clearly, the cell is not Markov |

**Careful with test 4.** Different next cells alone prove nothing: a random world does that too. The proof is that the **past** changes the proportions.

## 7. Check yourself

1. A robot sees its wheel angle but not its wheel speed. Is the state Markov?
2. FrozenLake is slippery. Is its state (the square number) Markov?
3. r = −1, γ = 0.9, V(s') = −20. Compute the TD target. Which part is a guess?
4. The same transition ends with `terminated`. Target?
5. Estimates −8, −12, −10 and the true value is −15. What is the bias?
6. You double the number of episodes, but the grid is too coarse. Which error stays?

<details><summary>Answers</summary>

1. No. The speed changes the future, and the previous angle would reveal it.
2. Yes. The result is random, but the history does not help to predict it.
3. −1 + 0.9 × (−20) = −19. The −18 is a guess.
4. −1: nothing follows.
5. The average is −10, so the bias is −10 − (−15) = +5: too optimistic.
6. The bias from the coarse cells.
</details>

## Cheat sheet

- Not Markov = the past would still help you to predict.
- Bootstrapping = a guess corrects a guess. Never after `terminated`.
- Bias = wrong on average. Variance = different each time.
- Bad state + bootstrapping = the bias spreads.

**Source:** [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), chapters 3, 6 and 7 · numbers computed by hand and from the gymnasium 1.4.0 dynamics

**Next:** [06 — Evaluation](06-evaluation.md)
