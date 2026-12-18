# 09g — Where this project can lead

> **Goal:** see the real potential of this project beyond the grade, in order of effort, and keep it as future work, not as a requirement.
> **You need:** this project done. Part 3 of the course (10-15) covers the theory.

## 1. What the project already proves (once done)

- You can take a published method, find its gaps, and reproduce it under a **defined protocol** with seeds, confidence intervals and pre-written hypotheses. That skill transfers to any ML or robotics project.
- You can justify a change with theory (shaping theorem, representation trade-offs) and **measure** it fairly.
- You built a small, modular RL codebase yourself.

## 2. Extensions in order of effort

| # | Extension | Effort | What it adds | Course |
|---|---|---|---|---|
| 1 | Write the project up as a short technical report in English (4-6 pages) on GitHub with a clean README and reproducible figures | 1-2 days after the grade | A portfolio piece; most public MountainCar repos lack multi-seed statistics (09e §2) | 09f |
| 2 | Value iteration on a model of your grid (the dynamics are known: simulate from each cell's centre) | 1 day | An approximate optimum for the same grid (approximate because of aliasing), to see how close Q-learning gets | 03b |
| 3 | Expected SARSA, Double Q-learning, n-step Q-learning on the same harness | 1 day each | Tests on-/off-policy and maximization-bias claims with your protocol | 06, 06b, 10 |
| 4 | Adaptive or non-uniform discretization | 2-4 days | Addresses aliasing where the car actually goes | 08, Sinclair et al. 2019 |
| 5 | DQN on MountainCar-v0 with the rl-baselines3-zoo settings as reference | 2-3 days | First neural agent; compare sample efficiency with your tabular agent | 11 |
| 6 | MountainCarContinuous-v0 with SAC or TD3 | 3-5 days | Continuous actions: the step to motors. Also where TD3, mentioned wrongly in the paper, actually belongs | 12-13 |
| 7 | Embedded demo: the 12 × 12 greedy policy is 144 action codes (144 bytes) on an ESP32 | 1-2 days for a simulated input; more for real hardware | RL meets your IoT background | 17, 20 (project A) |
| 8 | Physical "mountain car": a motorized cart on a U-shaped track with an encoder, running the lookup table | weeks; feasibility unverified | A real sim-to-real gap to measure | 14, 19 |
| 9 | ROS 2 (Jazzy or Lyrical, both LTS) + simulator, robot wrapped as a Gymnasium environment | weeks | Robot software integration | 14 |

## 3. The robotics path, step by step

1. **Representation:** tables → tile coding (done here) → neural networks (11).
2. **Actions:** discrete → continuous (12-13, MountainCarContinuous).
3. **Simulators:** Gymnasium classic control → MuJoCo (13-14). For training, MuJoCo with Gymnasium is simpler and faster than Unity.
4. **Robot stack:** ROS 2 node wrapped as a Gymnasium environment (step publishes a command and waits for the next state; reset is a service call; watch out for simulation time and lockstep).
5. **Unity, if you want visualization or a digital twin:** Unity Robotics Hub (ROS-TCP-Connector + ROS-TCP-Endpoint), ROS2 For Unity (native), or Unity ML-Agents with `UnityToGymWrapper` (classic gym API, single agent: expect adapter work for Gymnasium).
6. **Real hardware:** domain randomization, system identification, action smoothing (14 §2-3, 19).

Details: 09c part IV. Full theory and build plans: [Part 4](../4-embedded-iot-robotics/README.md), chapters 16 to 20.

## 4. What not to do now

- Don't start any of this before the report is submitted.
- Don't add DQN or SAC to the graded project: the assignment asks for tabular Q-learning and a deep analysis, not more methods.

**Back to:** [project hub](README.md) · [course map](../README.md)
