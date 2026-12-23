# 09e — Related implementations and what they teach you

> **Goal:** know what others have already done on MountainCar, what numbers they report, and how your project compares, so you can write a credible *État de l'art* and answer "why is your result better or worse than X?".
> **You need:** 09a. **Time:** 1 h. **Checked:** GitHub and the literature, 13 Dec 2026.

**How to read this page.** Peer-reviewed papers and textbooks are evidence. GitHub repositories and blogs are *implementations*: useful to compare design choices, but their numbers are self-reported, usually from one seed and one protocol. Never put a repository's number next to yours as if it were the same measurement. If you cite one, say "reported by the authors of the repository".

---

## 1. Reference implementations (high quality, widely used)

| Source | What it contains | Why it matters to you |
|---|---|---|
| Sutton & Barto (2018), *RL: An Introduction*, 2nd ed., Example 10.1 and Figure 10.1-10.2 | Mountain Car with semi-gradient Sarsa, 8 tilings | The textbook baseline for improvement B |
| ShangtongZhang/reinforcement-learning-an-introduction (GitHub, about 14.8k stars), `chapter10/mountain_car.py` | Python replication of the book's Mountain Car figures. Uses Sutton's `tiles3` tile coder with hashing (index hash table of 2,048), 8 tilings, step size divided by the number of tilings, α ∈ {0.1, 0.2, 0.5} in Figure 10.2 | Confirms the α / n rule and the asymmetric offsets: in `tiles3`, tiling i is displaced by i·(1, 3) / n of a tile (the "2·tiling" increment in the code). Read it **after** writing your own tile coder |
| Rich Sutton's tile-coding software, `tiles3` (incompleteideas.net) | The original tile coder used in the book | Cite it if you mention hashing |
| dennybritz/reinforcement-learning (GitHub, about 22k stars), `FA/` | Q-learning with linear function approximation on MountainCar (RBF features), plus a summary of why function approximation lacks guarantees | A third representation (RBF) to mention in the state of the art |
| DLR-RM/rl-baselines3-zoo, `hyperparams/dqn.yml` | Tuned DQN for MountainCar-v0: 120k timesteps, lr 4e-3, γ = 0.98, 256×256 network, final ε 0.07 | What a deep baseline needs; a fair "future work" pointer, not a comparison you must run |
| Farama-Foundation/Gymnasium | The environment code and registration (`max_episode_steps=200`, `reward_threshold=-110.0`) | The ground truth for environment facts |
| google-research/rliable (archived 2024) | Library behind Agarwal et al. (2021): IQM, stratified bootstrap CIs | Background for your statistics; you can do the same with numpy |

## 2. Student and coursework repositories (self-reported, for design comparison only)

These appeared in a GitHub search for tabular Q-learning, tile coding and reward shaping on MountainCar. All have 0-2 stars; I read only their READMEs.

| Repository | Design | Reported result (by its authors) | Lesson for you |
|---|---|---|---|
| Mahdi-Jadidi/RL_q-learning | 40 × 40 buckets, α = 0.1, γ = 0.99, ε min 0.01, 100k episodes, one seed | evaluation mean −108.75 (best −101, worst −115) | Finer grid + larger α + long budget can reach −110. One seed only |
| mahditaati/q-learning-mountain-car (Univ. of Tehran coursework) | 40 × 40, 100k episodes per ε strategy; training bonus "+10·\|v\|" (not potential-based); also a position potential and a reward-hacking example | "solved" (last-100 mean ≥ −110) after 175,310 episodes; greedy −113.6; 5 × 5 grid −186.9, 40 × 40 −124.4, 100 × 100 −143.5 | Shows the bins sweet spot (your H1) and the reward-hacking risk (09d §1.2) |
| leonar-socarras/mountain_car (Univ. de La Sabana, Master's coursework) | tabular Q-learning 20 × 20, 20k episodes vs DQN 2.5k episodes; CI, citation file, AI-use declaration | Q-learning −123.0 ± 16.4 (98/100 successes), DQN −96.7 ± 7.6 (100/100), over 100 evaluation episodes | Good model of a reproducible repo layout and honest reporting. Their ± is over evaluation episodes, not seeds |
| crzyc0d3r/mountain-car-tile-coding, ArYan001500/rl-project-3-mountain-car-tile-sarsa, SunilMadhow/MountainCar-algorithm | tile coding + semi-gradient SARSA | not checked | The textbook method is a common assignment: your contribution is the controlled comparison with Q-learning on a grid, not tile coding itself |
| ManuelCM74/mountaincar-exploration-study | SARSA, DQN, Double DQN, reward shaping | not checked | Others combine many methods; you win by rigour, not by quantity |

**What this tells you:**

1. Reaching about −110 with a tabular grid is possible, but the repos that report it use finer grids (40 × 40), larger α (0.1) and around 100k+ episodes. That supports the budget check (E2 of 09c) and the bins hypothesis H1.
2. Almost none report several **training seeds** with confidence intervals. That is the gap your protocol fills.
3. Most "shaping" bonuses found (velocity bonus) are **not potential-based**. Your energy potential with the Ng et al. guarantee is a real methodological difference you can defend.

## 3. Literature beyond the paper (for *État de l'art*)

| Work | Contribution | Use |
|---|---|---|
| Moore (1990), PhD thesis, Univ. of Cambridge | Origin of the Mountain Car task | Problem origin (not re-opened: check details) |
| Sutton (1996), NeurIPS 8, *Generalization in RL: successful examples using sparse coarse coding* | Sarsa(λ) with tile coding (CMAC) on Mountain Car | Classic evidence for coarse coding (not re-opened) |
| Watkins & Dayan (1992), *Machine Learning* 8 | Q-learning convergence | Theory |
| Even-Dar & Mansour (2003), JMLR 5 | Learning-rate schedules for Q-learning | Your "decay" choice |
| Ng, Harada & Russell (1999), ICML | Potential-based shaping | Improvement A |
| Wiewiora (2003), JAIR 19 | Shaping ≡ Q initialization | Improvement A discussion |
| Pardo et al. (2018), ICML | Time limits in RL | Truncated handling |
| Henderson et al. (2018), AAAI; Agarwal et al. (2021), NeurIPS | Reproducibility and statistics in RL | Protocol |
| Sinclair, Banerjee & Yu (2019), arXiv 1910.08151 | Adaptive discretization | Future work |
| Belamfedel Alaoui & Saoud (2024), arXiv 2406.01548 | Discretization via symbolic abstractions | Related work (preprint) |
| Unzueta (2022), Towards Data Science | Tabular 200 × 200 vs RBF, Q-learning vs SARSA | Blog; mention as implementation only |

## 4. Links

- https://github.com/ShangtongZhang/reinforcement-learning-an-introduction
- http://incompleteideas.net/tiles/tiles3.html (Sutton's tile coder page; check the exact URL)
- https://github.com/dennybritz/reinforcement-learning
- https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/dqn.yml
- https://github.com/Farama-Foundation/Gymnasium
- https://github.com/google-research/rliable
- https://github.com/Mahdi-Jadidi/RL_q-learning
- https://github.com/mahditaati/q-learning-mountain-car
- https://github.com/leonar-socarras/mountain_car

**Next:** [09h — Research update, 14 Dec](09h-research-update-2026-12-14.md) · [Part 2 hub](README.md)
