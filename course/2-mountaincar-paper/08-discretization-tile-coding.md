# 08 — Continuous states: discretization and tile coding

> **Question:** how do you fit a continuous state into a table, and what does it cost?
> **You need:** [02](../1-foundations/02-states-markov-mdp.md) (Markov), [05](../1-foundations/05-td-prediction.md) (bootstrapping), [06](../1-foundations/06-sarsa-q-learning.md) (Q-table). **Maths:** [0a](../0-prerequisites/0a-maths-for-rl.md), section 7 (floor, clip).
> **Project rule:** you write the project code. This page gives rules, numbers and tests, not the solution.

## 1. The problem

**Rule 1.** A table needs a finite number of rows. MountainCar's position and velocity are real numbers, so you must group them.

```mermaid
flowchart LR
    O["observation<br/>(−0.5, 0.02)"] --> R{"representation"}
    R -- "one grid" --> G["1 active cell<br/>(4, 7)"]
    R -- "n shifted grids" --> T["n active tiles"]
    G --> Q["Q(s,a) = value of the cell"]
    T --> S["Q(s,a) = sum of the n tile weights"]
```

![One grid with one active cell, next to four shifted tilings with four active tiles](../assets/08-grid-vs-tiles.png)

## 2. One grid: the index formula

```
index = floor( (x − low) / (high − low) · N ),  then limited to 0 … N − 1
```

- **low, high**: bounds of the variable. **N**: number of bins.
- **floor**: round down. The limit matters for x = high, which would give index N, outside the table.

**Example.** Position −0.5, N = 12, bounds [−1.2, 0.6]:

1. Distance from the bottom: −0.5 + 1.2 = 0.7
2. Fraction of the range: 0.7 / 1.8 = 0.3889
3. Times 12: 4.667
4. Round down: **cell 4**

Velocity 0.02: (0.02 + 0.07) / 0.14 × 12 = 7.71, so **cell 7**. Meaning: the car is in cell (4, 7), the blue square above.

| Grid | Cells | Q-values (× 3 actions) |
|---|---|---|
| 12 × 12 | 144 | 432 |
| 20 × 20 | 400 | 1,200 |
| 40 × 40 | 1,600 | 4,800 |

## 3. Coarse or fine?

| | Few large cells | Many small cells |
|---|---|---|
| visits per cell | many: learns fast | few: learns slowly |
| precision | low | high |
| mixes different states (*aliasing*) | a lot | little |
| shares learning between neighbours | yes, inside the cell | no |

**Rule 2.** The best N depends on the training budget. This is hypothesis H1 of the project.

**Rule 3.** A cell is not a Markov state. The real state (x, v) is Markov, but the cell number hides where you are inside the cell.

**Example.** 12 × 12 grid. Two cars are in cell (4, 6). Both push right.

| | Car A | Car B |
|---|---|---|
| real state | x = −0.59, v = 0.001 | x = −0.46, v = 0.011 |
| what the agent sees | cell (4, 6) | cell (4, 6) |
| after one push | x = −0.5875 | x = −0.4485 |
| next position cell | **4** | **5** |

Same cell, same action, different futures. The previous cell gives a clue: a car that just came from cell 3 is probably near the left edge. The past helps, so the cell is not Markov ([02](../1-foundations/02-states-markov-mdp.md), section 2).

| Consequence | Explained in |
|---|---|
| the stored value is an average of different situations, wrong for each one | [05](../1-foundations/05-td-prediction.md), section 7 |
| bootstrapping copies this error into the neighbouring cells | [05](../1-foundations/05-td-prediction.md), section 7 |
| the convergence guarantee to Q\* does not apply | [06b](../1-foundations/06b-convergence-and-choice.md), section 3 |

**Repairs:** smaller cells, or tile coding (section 4).

**Test it on your grid.** For one cell and one action, group the next cells by the **previous** cell. If the groups differ clearly, the cell is not Markov. Different next cells alone prove nothing: a random world does that too.

**Rule 4.** Most cells are never used at first. With 500 random episodes, only **26 of 144** cells are visited, and 6 cells receive 90% of the visits.

![Cells of a 12 by 12 grid visited by a random agent](../assets/08-random-coverage.png)

**Read it:** the random agent stays at the bottom of the valley. The cells that lead to the flag (right side, positive speed) are never seen.

## 4. Tile coding

**Idea.** Ask several coarse maps, each shifted a little, and add their answers. Neighbours share most tiles, so they share learning. The shifts still tell them apart.

| Step | Rule |
|---|---|
| activate | each tiling gives exactly one active tile, so n tilings give n |
| read | Q(s,a) = sum of the n active weights |
| update | each active weight moves by (α/n)·δ |

**Why α/n?** All n weights move together. Dividing by n makes the total change α·δ, as with one table.

**Example.** n = 8, α = 0.4, δ = −2. Each weight moves by 0.05 × (−2) = −0.1. The sum moves by 8 × (−0.1) = **−0.8** = α·δ.

**Shifts.** Sutton & Barto (section 9.5.4) recommend displacement (1, 3) in two dimensions and n ≥ 8 (a power of 2, at least 4 × the number of dimensions).

- Tiling i moves by i·(1, 3)/n of a tile. In one dimension a shift of a full tile changes nothing, so only the remainder counts.
- With the simple shift (1, 1), the generalization shows diagonal artefacts.

**Memory.** Shifted tilings need one extra tile per dimension to cover the edges:

```
weights = n · (m + 1)² · 3          n tilings of m × m tiles, 3 actions
```

8 tilings of 8 × 8: 8 × 81 × 3 = **1,944** weights, against 432 for the 12 × 12 table.

**Rule 5.** Tile coding is no longer a table. It is linear function approximation ([10](../3-beyond-tables/10-beyond-tables.md)).

**Rule 6 (best unit test).** One tiling with no shift must give exactly the same result as the plain grid.

## 5. Grid or tiles?

| Question | One grid | Tile coding |
|---|---|---|
| simplest to explain | yes | no |
| learns from neighbours | no | yes |
| convergence theory | guaranteed only for Markov cells | none for off-policy Q-learning in general |
| evidence on MountainCar-v0 (Strobel, 2022; 10 runs, 10,000 episodes) | mean test reward −145.9 | above −110, solved after about 1,000 episodes |

Strobel's grid has 19 × 15 cells and its tile coder 7 tilings of 14 × 14. Details in [09h](09h-research-update-2026-12-14.md).

## 6. Your tests before any training

1. Lowest corner → (0, 0). Highest corner → (N−1, N−1).
2. (−0.5, 0.02) with 12 bins → (4, 7).
3. Tile coder: always n active tiles, all indices inside the table.
4. Two very close states share most tiles; two distant states share none.
5. One tiling without shift = grid, on thousands of random states.

## 7. Traps

| Trap | Effect |
|---|---|
| no limit on the top edge | index error exactly when the car is fastest |
| `int()` instead of `floor` on negative numbers | rounds toward 0: wrong cell |
| α not divided by n | effective step n times too large: divergence |
| same α for grid and tiles | unfair comparison: tune both with the same effort |

## 8. Robotics link

- Grids die with dimensions: 20 bins on 12 joint variables give 20¹² ≈ 4 × 10¹⁵ cells.
- Tile coding costs n lookups and additions, with no multiplication in the read. It suits small microcontrollers.

## 9. Exercises

1. 10 position bins: which bin holds −0.5? And 0.6?
2. 20 velocity bins: which bin holds 0.01?
3. 8 tilings of 8 × 8 against one 64 × 64 grid: count the weights per action, ignoring the extra edge tiles.
4. Which cells stay empty for ever, even for a perfect agent?

<details><summary>Answers</summary>

1. 0.7/1.8 × 10 = 3.89 → 3. And 0.6 → 10, limited to 9.
2. 0.08/0.14 × 20 = 11.43 → 11.
3. 512 against 4,096. The tiles use 8 times less memory and share learning.
4. Combinations the physics forbids, such as high speed to the right at the far left wall.
</details>

## Cheat sheet

- Index = floor(fraction × N), then limit.
- Coarse = fast and crude. Fine = slow and precise.
- n tilings → n active tiles → sum to read, α/n to update.
- One tiling = the grid.

**Sources:** [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html), sections 9.5.3, 9.5.4 and Example 10.1 · [Strobel, 2022](https://autosys.informatik.haw-hamburg.de/papers/2022StrobelSebastian.pdf) · coverage measured on gymnasium 1.4.0

**Next:** [09 — Project guide](09-mountaincar-project.md)
