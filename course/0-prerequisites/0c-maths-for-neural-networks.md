# 0c — Extra maths for neural networks

> **Question:** what are gradients, matrices and Gaussians, without a maths degree?
> **You need:** [0a](0a-maths-for-rl.md). **Read it before:** chapters 10 to 14. You do not need it for the MountainCar project.

## 1. The derivative is a slope

**Idea.** Turn x a little. How much does f(x) change? That ratio is the derivative, written f'(x) or df/dx.

```
derivative ≈ ( f(x + small) − f(x) ) / small
```

**Example.** f(x) = x² at x = 3, with small = 0.01:

1. f(3.01) = 9.0601
2. Change: 0.0601
3. Ratio: 0.0601 / 0.01 = 6.01, so the slope is about **6**

The exact rule for x² is 2x, and 2 × 3 = 6.

| Derivative | Meaning |
|---|---|
| positive | f goes up when x goes up |
| negative | f goes down when x goes up |
| zero | flat: maybe a minimum or a maximum |

Velocity is the derivative of position. You already know this idea from [0b](0b-physics-mechanics.md).

## 2. Gradient descent: walk downhill

**Idea.** You are in fog on a hill and you want the valley. Feel the slope under your feet, take a small step down, repeat.

```
x ← x − α × slope
```

**Example.** Minimize (x − 5)². Its slope is 2(x − 5). Start at x = 0 with α = 0.1:

| Step | x | Slope | New x |
|---|---|---|---|
| 1 | 0 | −10 | 0 + 1.0 = 1.0 |
| 2 | 1.0 | −8 | 1.0 + 0.8 = 1.8 |
| 3 | 1.8 | −6.4 | 2.44 |

It approaches 5. With α = 1 it jumps from 0 to 10, back to 0, and never settles.

**Gradient ∇** = the list of slopes, one per parameter. With 4,000 weights it is a list of 4,000 numbers. Each weight gets its own small step.

**Rule 1.** To **minimize** an error, subtract the gradient. To **maximize** a reward, add it. DQN does the first ([11](../3-beyond-tables/11-dqn.md)), policy gradients do the second ([12](../3-beyond-tables/12-policy-gradients.md)).

## 3. The chain rule

**Idea.** Gears in a row. If gear A turns B twice as fast, and B turns C three times as fast, then A turns C 2 × 3 = 6 times as fast. Slopes in a chain **multiply**.

*Backpropagation* applies this rule from the output of a network back to every weight. PyTorch does it for you. You need the idea, not the algebra.

## 4. Vectors and matrices

| Object | What it is | Example |
|---|---|---|
| vector | a list of numbers | state [position, velocity] = [−0.5, 0.02] |
| dot product | multiply pairs, then add | [1, 2]·[3, 4] = 3 + 8 = **11** |
| matrix × vector | one dot product per row | 2 rows give 2 outputs |

**Rule 2.** A matrix with 64 rows and 3 columns takes 3 numbers and gives 64. It stores 64 × 3 = 192 weights. You will count memory on a microcontroller this way ([17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md)).

## 5. A neural network in five lines

```mermaid
flowchart LR
    X["inputs<br/>sensors"] --> L1["weighted sums<br/>+ bias"] --> R["bend<br/>ReLU or tanh"] --> L2["weighted sums<br/>+ bias"] --> Y["outputs"]
```

1. A layer computes weighted sums of its inputs.
2. A **bias** is a constant added to each sum.
3. An **activation** bends the result. ReLU(z) = max(0, z): negative becomes 0.
4. Without the bend, ten layers would equal a single one: a straight line.
5. Training = gradient descent on the weights.

**Example, one neuron.** Inputs [2, −1], weights [0.5, 1], bias 0.3: 2 × 0.5 + (−1) × 1 + 0.3 = **0.3**. ReLU(0.3) = 0.3.

| Activation | Output range | Used for |
|---|---|---|
| ReLU | 0 and above | hidden layers; very cheap on a microcontroller |
| tanh | −1 to 1 | motor commands, because it respects limits |
| softmax | positive, sum = 1 | probabilities of discrete actions |

**Softmax example.** Scores [1, 0]: exp(1) = 2.718 and exp(0) = 1. Probabilities: 2.718/3.718 = **0.73** and **0.27**.

## 6. The Gaussian: random but controlled

**Idea.** Most values fall near the centre μ (mu), few fall far away. σ (sigma) says how wide the bell is. About 68% of the values fall within μ ± σ, and about 95% within μ ± 2σ.

**In robotics** the network outputs μ, the motor command. Exploration adds noise of size σ. Example: μ = 0.4 and σ = 0.1 try commands mostly between 0.3 and 0.5.

## 7. Why "log-probability" appears

Policy gradients use ln π(a|s), the logarithm of the probability of the chosen action.

1. ln grows when the probability grows. Pushing ln up pushes the probability up.
2. A whole episode is a product of many probabilities. ln turns the product into a sum, which is easy to handle.

| Probability | 1 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|
| ln | 0 | −0.69 | −2.30 | −4.61 |

## 8. Entropy: how undecided is the policy?

Entropy H = −Σ p × ln p, summed over the actions (p = the probability of each). With ln the unit is the *nat*.

- Two actions at 50% and 50%: undecided, high entropy. −(0.5 × ln 0.5 + 0.5 × ln 0.5) = **0.69**.
- 99% and 1%: almost decided, low entropy. −(0.99 × ln 0.99 + 0.01 × ln 0.01) = 0.010 + 0.046 = **0.06**.

SAC ([13](../3-beyond-tables/13-ppo-sac.md)) gives a small bonus for entropy. The agent keeps exploring instead of fixing its choice too early.

## 9. Check yourself

1. f(x) = x². What is the slope at x = −2? Which way do you walk to go down?
2. Compute [2, 0, 1]·[3, 5, −1].
3. A layer has 64 inputs and 64 outputs, with biases. How many parameters?
4. ReLU(−3) and tanh(0)?
5. μ = 0, σ = 0.2, and the motor accepts −1 to 1. Will the noise often hit the limit?

<details><summary>Answers</summary>

1. −4. The slope is negative, so going right goes down.
2. 6 + 0 − 1 = 5.
3. 64 × 64 + 64 = 4,160.
4. 0 and 0.
5. No. The limit is 5σ away, which almost never happens.
</details>

**Next:** [10 — Beyond tables](../3-beyond-tables/10-beyond-tables.md)
