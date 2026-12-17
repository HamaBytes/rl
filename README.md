# rl-lab

Reinforcement learning study lab: course notes, notebooks, and small projects.

## Layout

```
course/        RL course: README.md (map), ROADMAP.md
               - 1-foundations/        00-07 class chapters + TP prep
               - 2-mountaincar-paper/  08-09i project pages; README.md = project hub
               - 3-beyond-tables/      10-15 toward robotics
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
