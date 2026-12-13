# rl-lab

Reinforcement learning study lab: course notes, notebooks, and small projects.

## Layout

```
course/        RL course: chapters 00-15 (09a-09g = MountainCar project pages), README.md (map + project hub), ROADMAP.md
archive/course/ earlier versions of the course
notebooks/     Jupyter notebooks and the media they produce
               - Qlearning_frozenLake.ipynb     Q-learning on FrozenLake
               - First_Visit_Monte_Carlo.ipynb  First-visit Monte Carlo (chess)
projects/      Standalone scripts
               - 01-mountaincar-qlearning/      Tabular Q-learning on MountainCar
src/rl_lab/    Python package (shared code)
```

## Setup

```
uv sync
```

## Run

```
cd projects/01-mountaincar-qlearning
uv run python q_learning.py --alpha 0.05
```

Open notebooks from `notebooks/` so their output files land next to them.
