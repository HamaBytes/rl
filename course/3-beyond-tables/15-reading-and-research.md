# 15 — Reading list and research path

> **Use:** what to read, in which order, and which research topics fit an embedded profile.

## 1. Where to learn

| Resource | Use it for |
|---|---|
| [Sutton & Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html) (free) | the reference book; chapters 2 to 6 = Part 1 |
| David Silver's UCL lectures (video) | a second explanation of Part 1 |
| [Hugging Face Deep RL course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) (free) | practice from DQN to PPO; online, but little maintained now |
| OpenAI Spinning Up | PPO and SAC, theory beside code |
| CleanRL (GitHub) | one algorithm = one readable file; open it **after** your own build |

## 2. Papers, in this order

| # | Paper | Question to answer while reading | Chapter |
|---|---|---|---|
| 1 | [Deep RL that Matters](https://arxiv.org/abs/1709.06560) | why can two honest teams get opposite results? | 07 |
| 2 | [DQN](https://arxiv.org/abs/1312.5602) | which problem does the replay buffer solve? | 11 |
| 3 | [PPO](https://arxiv.org/abs/1707.06347) | what exactly is clipped? | 13 |
| 4 | [SAC](https://arxiv.org/abs/1801.01290) | why reward indecision? | 13 |
| 5 | [Domain randomization](https://arxiv.org/abs/1703.06907) | what is randomized, and how widely? | 14 |
| 6 | [ANYmal, learned actuators](https://arxiv.org/abs/1901.08652) | why model the motor with a network? | 14 |
| 7 | [Challenges of real-world RL](https://arxiv.org/abs/1904.12901) | which of the nine does your project meet? | 19 |
| 8 | [ACES](https://arxiv.org/abs/1909.01968) | how do they avoid learning from zero on each node? | 18 |
| 9 | [Learning to Fly in Seconds](https://arxiv.org/abs/2311.13081) | what makes training so fast? | 17, 19 |

**Read a paper in 45 minutes:** abstract, figures, conclusion, then method only if you will build it. Write five lines: problem, idea, result, limit, next test.

## 3. Research topics that fit your profile (opinion)

| Topic | Why you | First experiment |
|---|---|---|
| sim-to-real on cheap hardware | few RL students master the chip and the motor | project D7 of [20](../4-embedded-iot-robotics/20-build-projects.md) |
| energy-aware learning on nodes | you already run an IoT server | project C6 |
| careful evaluation | cheap, and often missing in papers | your MountainCar reproduction ([09i](../2-mountaincar-paper/09i-next-level-paper.md)) |
| security of learned controllers | IoT + RL | the reacting jammer of [21](../5-security-and-projects/21-rl-for-cybersecurity.md), section 3 |

A good topic is one sentence with a measurable answer. "RL for robots" is a field. "Does delay randomization reduce falls of a 1 kg balancing robot?" is a topic.

**Next:** [Part 4 — Embedded, IoT, robotics](../4-embedded-iot-robotics/README.md)
