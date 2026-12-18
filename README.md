# rl-lab

Reinforcement learning study lab: course notes, notebooks, and small projects.

## Layout

```
course/        RL course (theory, no solution code): README.md (map), ROADMAP.md
               - 0-prerequisites/          maths and physics from zero
               - 1-foundations/            00-07c bandits, MDP, Bellman, TD, Q-learning, evaluation
               - 2-mountaincar-paper/      08-09j project pages; README.md = project hub
               - 3-beyond-tables/          10-15 neural networks, sim-to-real
               - 4-embedded-iot-robotics/  16-20 control, microcontrollers, IoT, safety, projects
               - 5-security-and-projects/  21-22 RL for cybersecurity, your own projects
archive/       earlier course versions; course-code/ = scripts behind the reference results (spoilers)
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
