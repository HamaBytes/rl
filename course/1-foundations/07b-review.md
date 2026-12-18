# 07b — Review of the foundations

> **Use:** test what you really know. Answer without looking, then open the answers and reread the chapters you missed.
> The goal is understanding, not an exam.

## 1. The map of the methods

```mermaid
flowchart TD
    A{"Model P, R known?"} -- yes --> DP["03b Dynamic programming"]
    A -- no --> B{"Learn at every step?"}
    B -- "no, wait for the end" --> MC["04 Monte Carlo"]
    B -- yes --> C{"Target uses"}
    C -- "max Q(s',·)" --> Q["06 Q-learning"]
    C -- "Q(s',a')" --> S["06 SARSA"]
    Q --> D{"States continuous?"}
    S --> D
    D -- "2 or 3 dimensions" --> T["08 grid or tile coding"]
    D -- "many, or images" --> N["10, 11 neural networks"]
    N --> E{"Continuous actions?"}
    E -- yes --> P["12, 13 policy gradient, PPO, SAC"]
```

## 2. One table to remember

| Method | Target | Model? | Waits for the end? | Bootstraps? |
|---|---|---|---|---|
| Value iteration | max_a Σ P·[R + γV(s')] | yes | – | yes |
| Monte Carlo | G | no | yes | no |
| TD(0) | r + γV(s') | no | no | yes |
| SARSA | r + γQ(s',a') | no | no | yes |
| Q-learning | r + γ max Q(s',·) | no | no | yes |
| Expected SARSA | r + γ Σ π(a'\|s')Q(s',a') | no | no | yes |

All learning updates: **old + step × (target − old)**.

## 3. Glossary English / French

| English | French | One line |
|---|---|---|
| reward | récompense | score of one step |
| return | retour | total discounted reward |
| policy | politique | what to do in each state |
| value function | fonction de valeur | expected return from a state |
| discount factor | facteur d'actualisation | weight of the future, γ |
| learning rate | taux d'apprentissage | step size, α |
| dynamic programming | programmation dynamique | solve with the model |
| temporal difference | différence temporelle | learn from one step |
| TD error | erreur TD | target − old guess |
| exploration / exploitation | exploration / exploitation | try / use |
| greedy policy | politique gloutonne | always the best known action |
| learning curve | courbe d'apprentissage | score against episodes |
| seed | graine | makes randomness repeatable |
| reward shaping | façonnage de la récompense | extra reward that guides |
| tile coding | codage par tuiles | several shifted grids |

## 4. Questions

**Concepts**

1. What is the difference between reward and value?
2. State the Markov property. Give one state that breaks it.
3. Why can γ = 1 be a problem?
4. What do you need to act optimally from Q\*? From V\*?
5. Why does Q-learning use a max?
6. `terminated` or `truncated`: what changes in the target, and why?
7. Which is biased, Monte Carlo or TD? Which has more variance?
8. Why is Q-learning off-policy?
9. Why does a table of zeros explore well on MountainCar but not on FrozenLake?
10. Which three conditions guarantee that tabular Q-learning converges?
11. Why test with ε = 0? Why train with several seeds?
12. What does a p-value of 0.03 mean?

**Calculations**

13. Rewards 0, 0, 1, γ = 0.9. G_0?
14. Q = 0.5, r = 0, max Q(s',·) = 0.8, α = 0.1, γ = 0.9. New Q?
15. Q = 0.4, r = −1, Q(s',·) = [0.2, 0.9, 0.5], a' = 0, α = 0.5, γ = 1. SARSA and Q-learning?
16. Success 0.74 over 100 episodes. Standard error?
17. MountainCar, γ = 0.99, flag 50 steps away. Value?

**Find the error**

18. "δ is close to 0 everywhere, so Q is correct."
19. "My agent got 74% on 100 episodes and yours 70%, so mine is better."
20. "I set ε = 0 from the start because exploration lowers the score."

<details><summary>Answers</summary>

1. Reward: good now. Value: good in the long run. ([03](03-values-bellman.md))
2. The present state is enough to predict the next one. Broken by: position without velocity. ([02](02-states-markov-mdp.md))
3. If episodes never end, the sum can be infinite. ([02](02-states-markov-mdp.md))
4. From Q\*: argmax. From V\*: argmax after a one-step lookahead, which needs P and R. ([03](03-values-bellman.md))
5. It estimates the value of acting greedily afterwards. ([06](06-sarsa-q-learning.md))
6. `terminated`: target = r, nothing follows. `truncated`: keep γ max Q(s',·), the state had a future. ([05](05-td-prediction.md))
7. TD is biased. Monte Carlo has more variance. ([05](05-td-prediction.md))
8. It acts ε-greedily but evaluates the greedy policy. ([06](06-sarsa-q-learning.md))
9. MountainCar's true values are negative, so 0 is optimistic. FrozenLake's are zero or positive. ([06](06-sarsa-q-learning.md))
10. All pairs updated forever, step sizes with Σα = ∞ and Σα² < ∞, a finite Markov problem with bounded rewards. ([06b](06b-convergence-and-choice.md))
11. ε = 0 shows the learned policy. Seeds show how much is luck. ([07](07-evaluation.md))
12. If the two methods were identical, a gap this large would appear 3% of the time. It is not "97% chance that A is better". ([07](07-evaluation.md))
13. 0.81.
14. 0.522.
15. SARSA −0.2; Q-learning 0.15.
16. 0.044.
17. −39.5.
18. The target is also a guess. Guesses can agree and be wrong.
19. The 4-point gap is smaller than its noise, about 6 points.
20. The agent can lock onto the first action that works. Lower ε only in the test.
</details>

**Next:** [08 — Discretization and tile coding](../2-mountaincar-paper/08-discretization-tile-coding.md), or [10 — Beyond tables](../3-beyond-tables/10-beyond-tables.md)
