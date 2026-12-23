# 0a — The maths you need, from zero

> **Question:** which maths does this course use, and what does each symbol mean in plain words?
> **You need:** addition, multiplication, fractions. Nothing else.
> **How to use it:** read it once, do the small examples on paper, then come back when a symbol blocks you.

## 1. The map

```mermaid
flowchart LR
    A["Symbols<br/>§2"] --> B["Sums<br/>§3"]
    B --> C["Discounting<br/>§4"]
    B --> D["Average and<br/>probability §5"]
    D --> E["Spread and noise<br/>§6"]
    C --> F["Return, Bellman<br/>chapters 02, 03"]
    D --> F
    A --> G["max, argmax, floor<br/>§7"]
    G --> H["Q-learning<br/>chapter 06"]
    F --> H
    I["old + step × error<br/>§8"] --> H
    E --> J["Evaluation<br/>chapter 07"]
```

You can do chapters 00 to 09 with this page alone. Derivatives wait until [0c](0c-maths-for-neural-networks.md).

## 2. Reading symbols

| You see | Say it | Meaning | Example |
|---|---|---|---|
| f(x) | "f of x" | a machine: x goes in, a number comes out | f(x) = 2x, so f(3) = 6 |
| Q(s, a) | "Q of s and a" | a machine with two inputs: situation and action | Q(valley, push right) = −60 |
| x_t | "x at time t" | the value at step number t | x_0 is the start |
| s' | "s prime" | the **next** s. Here it is not a derivative | s = now, s' = one step later |
| x ∈ [0, 1] | "x is in 0 to 1" | x is between 0 and 1, ends included | 0.3 ∈ [0, 1] |
| x ← x + 1 | "x becomes x + 1" | replace the old value, as in a program | 4 becomes 5 |
| ≈ | "about" | rounded | 1/3 ≈ 0.333 |
| \|x\| | "absolute value" | the size without the sign | \|−3\| = 3 |
| Q\* | "Q star" | the best possible Q | |

Greek letters are only names:

| Letter | Name | Role in this course |
|---|---|---|
| α | alpha | learning rate: how big a correction you make |
| γ | gamma | discount: how much the future counts |
| ε | epsilon | how often you act at random |
| δ | delta | error, or surprise |
| π | pi | the policy: the rule that picks actions (not 3.14, unless an angle is involved) |
| θ | theta | an angle, or the weights of a neural network |
| Φ | phi (capital) | potential: a score given to a state |

## 3. Sums: the Σ sign

**Idea.** Σ means "add all of these". It is a `for` loop that accumulates.

```
Σ_i x_i  =  x_1 + x_2 + x_3 + …
```

**Example.** Rewards −1, −1, −1, +10. Σ r = −1 − 1 − 1 + 10 = **7**.

**Weighted sum.** Multiply each item by its importance, then add. Example: 0.5 × 10 + 0.5 × 4 = **7**.

## 4. Powers and discounting

**Powers.** γ³ = γ × γ × γ. And γ⁰ = 1, always. With a number below 1, powers shrink:

| n | 1 | 2 | 10 | 100 |
|---|---|---|---|---|
| 0.99ⁿ | 0.99 | 0.980 | 0.904 | 0.366 |
| 0.9ⁿ | 0.9 | 0.81 | 0.349 | 0.00003 |
| 0.5ⁿ | 0.5 | 0.25 | 0.001 | almost 0 |

**Intuition.** γ works like the opposite of bank interest. Money later is worth less than money now. With γ = 0.9, a reward of 10 that arrives in 2 steps is worth 0.81 × 10 = **8.1** today.

**The one series to know.** Add 1 + γ + γ² + γ³ + … for T terms:

```
S = (1 − γ^T) / (1 − γ)          and for an endless sum:  S = 1 / (1 − γ)
```

- **γ**: discount, below 1. **T**: number of terms.

**Why is it true?** A two-line trick:

1. S = 1 + γ + γ² + … + γ^(T−1)
2. γS = γ + γ² + … + γ^T. This is the same list, moved by one place.
3. Subtract: S − γS = 1 − γ^T. All the middle terms cancel.
4. Divide by (1 − γ).

**Example.** γ = 0.5 and T = 3. Directly: 1 + 0.5 + 0.25 = 1.75. Formula: (1 − 0.125)/(0.5) = **1.75**. Same.

**Where you use it.** In MountainCar every step costs −1. An agent that never arrives has the value −1/(1 − 0.99) = **−100**. So with γ = 0.99 every Q-value lives between −100 and 0. With γ = 1 there is no such floor: the sum never stops growing.

## 5. Probability and expected value

**Probability** = how often something happens, from 0 (never) to 1 (always). All the cases together add up to 1.

- P(s' | s, a) reads "probability of landing in s', **given** that you are in s and do a". The bar | means "given that".

**Expected value E[·]** = the average you get if you repeat the experiment very many times.

```
E[X] = Σ (value × its probability)
```

**Example.** A slippery robot gains 10 with probability 0.7 and loses 5 with probability 0.3:

1. 0.7 × 10 = 7
2. 0.3 × (−5) = −1.5
3. Sum = **5.5**

Meaning: no single try gives 5.5. Over 1,000 tries the average is close to 5.5.

**Rule 1.** When you do not know the probabilities, replace E[·] by the average of real tries. That sentence is the whole idea of learning from experience.

## 6. Spread: variance and standard deviation

**Idea.** Two agents can have the same average, and one of them can be unreliable. The standard deviation says how far results usually are from the average.

**Example.** Scores 8, 10, 12:

1. Average: 10
2. Distances: −2, 0, +2
3. Squares: 4, 0, 4 (squaring removes the sign)
4. Variance: (4 + 0 + 4) / (3 − 1) = 4
5. Standard deviation: √4 = **2**

Read "10 ± 2". We divide by n − 1, not by n, because the average itself was estimated from the same data.

**Rule 2.** Averaging n independent tries divides the noise by √n. So 4 times more tries give only 2 times less noise.

| Word | Plain meaning |
|---|---|
| **bias** | wrong in the same direction each time: a scale that always shows +2 kg |
| **variance** | different each time: a scale that jumps around the right value |

## 7. max, argmax and floor

Q-values of one state: left −12, nothing −14, right −9.

| Operation | Answer | Meaning |
|---|---|---|
| max | **−9** | the best **value** |
| argmax | **right** | **which** action gives it |

**Trap.** Among negative numbers, the largest is the one closest to 0. −9 is better than −12.

**floor** = round down to the integer below. floor(4.67) = 4. But floor(−0.3) = **−1**, not 0.

**clip** = keep a number inside limits. clip(15, 0, 11) = 11.

## 8. The most important line of the course

```
new estimate = old estimate + step × (target − old estimate)
```

- **target − old estimate** is the error: how wrong you were.
- **step** (α) says which part of the error you correct.

**Example.** You believe the trip takes 20 min. Today it took 30. With α = 0.1: 20 + 0.1 × (30 − 20) = **21 min**. One bad day does not erase your experience.

| α | What happens |
|---|---|
| 0 | you never learn |
| 0.1 | you learn slowly and noise averages out |
| 1 | you forget the past and believe only today |

Electronics already uses this line: it is the **first-order low-pass filter** that smooths a noisy sensor.

**Rule 3.** Monte Carlo, SARSA, Q-learning and even neural networks use this line. Only the target changes.

## 9. Exponential and logarithm (light version)

- **exp(x)** = e^x with e ≈ 2.718. It is always positive and grows very fast.
- **ln** (or log) undoes it: ln(exp(x)) = x. It answers "which power do I need?".
- Useful property: ln(a × b) = ln a + ln b. Products become sums.
- **log₁₀** answers "which power of **10**?": log₁₀(1,000) = 3, log₁₀(1) = 0, log₁₀(0.1) = −1. Each step of 1 is a factor of 10. The schedule of [09k](../2-mountaincar-paper/09k-schedule.md) uses it.

**Example: half-life of an error.** With α = 0.008, each update keeps 99.2% of the error. How many updates until half remains? You need 0.992ⁿ = 0.5, so n = ln 0.5 / ln 0.992 ≈ **86**. This explains why the paper's agent learns slowly. (Page 09b uses the shortcut 0.693/α, which gives 87.)

## 10. Check yourself

1. Compute Σ of 0.9ᵗ for t = 0, 1, 2. Then check it with the formula.
2. A sensor message arrives with probability 0.8. A success gives +1 and a failure gives −2. Expected value?
3. Values: −3, −7, −2. Give max and argmax (positions 0, 1, 2).
4. Estimate 50, target 40, α = 0.2. New estimate?
5. With γ = 0.9, what is an endless reward of 1 per step worth?
6. Compute floor((0.02 + 0.07) / 0.14 × 12).

<details><summary>Answers</summary>

1. 1 + 0.9 + 0.81 = 2.71. Formula: (1 − 0.729) / 0.1 = 2.71.
2. 0.8 × 1 + 0.2 × (−2) = 0.4.
3. max = −2, argmax = 2.
4. 50 + 0.2 × (−10) = 48.
5. 1 / (1 − 0.9) = 10.
6. 0.09 / 0.14 = 0.643, × 12 = 7.71, floor = 7. You just discretized a velocity.
</details>

**Next:** [0b — Physics and mechanics](0b-physics-mechanics.md)
