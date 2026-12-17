# 09d — Reward shaping without changing the task (improvement A)

> **Goal:** understand, derive and defend potential-based reward shaping for MountainCar well enough to implement it alone and answer any examiner question about it.
> **You need:** 01, 04, 06, 09b sections 1-3. **Time:** about 2 h. **Class:** not in class.
> **Reading:** Ng, Harada & Russell, *Policy invariance under reward transformations*, ICML 1999 (https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html); Wiewiora, *Potential-based shaping and Q-value initialization are equivalent*, JAIR 19, 2003 (https://www.jair.org/index.php/jair/article/view/10338).

---

## 1. Concepts

### 1.1 Why MountainCar needs help

Every step gives −1 until the flag. Before the first success, all actions look equally bad: the reward carries **no direction**. The agent only learns after it reaches the flag by luck (or thanks to optimistic initialization, 04 §1.6). Shaping adds a learning signal that points the right way **before** the first success.

### 1.2 The danger: changing the task by accident

A naive bonus, for example "+10 × height", changes what is optimal. The classic failure is **reward hacking**: the agent learns to stay high on the left hill and collect the bonus forever instead of finishing. At least one student repository on GitHub shows a reward-hacking example on this exact environment (09e). Your examiner will know this risk.

### 1.3 Potential-based shaping (the safe form)

Pick any function Φ(s) of the state (the *potential*) and learn with

```
r' = r + γ·Φ(s') − Φ(s)
```

**Theorem (Ng et al., 1999, informal):** for any Φ, the optimal policy with r' is the same as with r. Conversely, if a shaping term is not of this form, there exist MDPs where it changes the optimal policy.

**Why, intuitively (telescoping).** Along an episode s₀, s₁, …, s_T with γ = 1, the extra rewards sum to

```
[Φ(s₁) − Φ(s₀)] + [Φ(s₂) − Φ(s₁)] + … + [Φ(s_T) − Φ(s_(T−1))] = Φ(s_T) − Φ(s₀)
```

It only depends on where you start and end, not on the path. So no path is favoured over another in the long run: only *learning speed* changes. With γ < 1 the same holds for the discounted sums: Q'(s,a) = Q(s,a) − Φ(s).

**Terminal state rule:** at the flag (`terminated`) use Φ(s') = 0. Otherwise the last-step term would not cancel. At a time-out (`truncated`) s' is a normal state: use Φ(s') as usual.

### 1.4 Choosing Φ from the physics

From the dynamics (09b §1): v' = v + (a−1)·0.001 − 0.0025·cos(3x). The gravity term is −dU/dx for

```
U(x) = (0.0025 / 3) · sin(3x)
```

so the mechanical energy is **E(x, v) = ½v² + (0.0025/3)·sin(3x)**. To reach the flag, the car must raise E: this is the paper's "reward the energy" idea (§III, §IV.B) made precise.

Range over the observation box (check it yourself):

- E_min = −0.0025/3 ≈ −0.000833, at the valley bottom (x ≈ −0.524), v = 0
- E_max = 0.0025/3 + ½·0.07² ≈ 0.003283

Scaled potential: **Φ(s) = c · (E(s) − E_max) / (E_max − E_min)**, so Φ ∈ [−c, 0]. c is a hyperparameter you test (for example 3 values).

Why Φ ≤ 0: by Wiewiora (2003), shaping acts like initializing Q at Q₀ + Φ(s). With Φ ≤ 0 and Q₀ = 0, low-energy states start pessimistic and high-energy states stay near the optimistic 0: exploration is pushed toward building energy.

### 1.5 What can still go wrong

| Risk | Why | What you do |
|---|---|---|
| c too small | the signal is lost next to −1 per step | test several c |
| c too large | Q-values far from [−100, 0]; with α = 0.008 it takes long to correct | test several c, watch the value range |
| Evaluating on r' | shaped scores are not comparable to the paper or to the baseline | always log and report the original r |
| Φ uses (x, v), the table uses the cell | the shaping term carries sub-cell information the table cannot represent | say it in the discussion; it may be part of why shaping helps (hypothesis, not established) |
| Semi-implicit Euler | x' = x + v' means E is only approximately conserved without force | irrelevant for the theorem: it holds for any Φ |

### 1.6 Hypothesis H-A (write it before running)

"With potential-based energy shaping, the number of episodes until the greedy evaluation mean reaches −110 (and stays there) decreases, and the final greedy score, measured on the original reward, is not worse, for at least one c among the 3 tested, at a 50k-episode budget, over 10 seeds."

Rejected if: the confidence intervals overlap for every c, or the final score drops significantly. Protocol: 09c part III.

---

## 2. Worked example: one step, two actions

State s = (x, v) = (−0.5, 0.02), γ = 0.99, c = 10.

- Φ(s)/c = (E(s) − E_max)/(E_max − E_min) ≈ −0.9509
- **Push right (a = 2):** v' = 0.02 + 0.001 − 0.0025·cos(−1.5) ≈ 0.02082, x' ≈ −0.47918, Φ(s')/c ≈ −0.9455. Shaping term = 10 × (0.99 × (−0.9455) − (−0.9509)) ≈ **+0.148**, so r' ≈ −0.852.
- **Push left (a = 0):** v' ≈ 0.01882, x' ≈ −0.48118, Φ(s')/c ≈ −0.9553. Shaping term ≈ **+0.051**, so r' ≈ −0.949.

Pushing in the direction of motion adds energy and gets the larger shaped reward. The original reward is −1 in both cases.

Note that both terms are positive: part of each term is (γ − 1)·Φ(s') ≈ +0.094 here, a constant-like drift that comes from Φ ≤ 0 and γ < 1. It is part of the potential-based form and cancels in the theorem; do not "fix" it.

---

## 3. What to implement (in words, no code)

1. A function E(x, v) and a function Φ(s) with c as a parameter, using E_min and E_max you computed.
2. A function returning the shaping term from (s, s', terminated, γ), with Φ(s') = 0 when terminated.
3. In the update only: target uses r + shaping term. The episode log keeps r.
4. Tests (09c §4): telescoping with γ = 1 on a recorded trajectory; value −Φ(s) at the flag; Φ within [−c, 0] on random states.

---

## 4. Exercises

**E1 (by hand).** Compute E_min and E_max from the observation bounds. Where in the state box is each reached?

**E2.** Show with the telescoping sum that a constant added to Φ changes nothing in the γ = 1 case. What happens with γ < 1?

**E3.** Reproduce the worked example for "no push" (a = 1). Rank the three actions by shaping term.

**E4.** Propose a non-potential bonus that would cause reward hacking in MountainCar, and describe the hacked behaviour.

**E5.** Why must shaped agents be compared with the baseline on the original reward, using the same evaluation seeds?

**E6.** The paper says it "rewards energy" but gives no formula. Write the two sentences of your report that turn its idea into your method.

---

## 5. Self-check (closed book)

1. State the shaping theorem and the telescoping argument.
2. Derive U(x) from the velocity update.
3. Why Φ(s') = 0 at the flag, but not at a time-out?
4. What does Wiewiora (2003) say, and why does it justify Φ ≤ 0?
5. Name two ways shaping can still hurt learning speed.

---

## Answers

- **E1:** E_min = −0.0025/3 at x = −π/6 ≈ −0.524 with v = 0. E_max = 0.0025/3 + ½(0.07)² at x = π/6 ≈ 0.524 with |v| = 0.07 (a corner the car never reaches in practice).
- **E2:** with γ = 1, Φ + k gives [Φ(s_T) + k] − [Φ(s₀) + k]: the same sum. With γ < 1 the constant adds (γ − 1)k per step, so learning dynamics change, but Φ + k is still a potential function: the theorem still applies and the optimal policy is unchanged.
- **E3:** no push: v' ≈ 0.01982, between the two. Ranking: right > none > left.
- **E4:** "+10 × height per step": the agent can stay high on the left slope, earning more than finishing quickly.
- **E5:** shaped rewards are a different scale; only the original −1 per step measures the task. Same seeds remove start-state luck.
- **Self-check 3:** the flag is absorbing with zero future value; a time-out is not a property of the state.
- **Self-check 5:** a badly scaled c; Q-values pushed far from their true range so a small α takes long to correct them.

**Next:** [09e — Related implementations](09e-related-implementations.md)
