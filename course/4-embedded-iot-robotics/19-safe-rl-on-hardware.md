# 19 — Safe RL on hardware

> **Question:** how do you let a machine try things without breaking itself or hurting someone?
> **You need:** [0b](../0-prerequisites/0b-physics-mechanics.md), section 8 · [16](16-control-and-rl.md).

## 1. The principle

**Rule 1.** A learned policy **proposes**. A simple, verified program **decides**.

```mermaid
flowchart LR
    P["learned policy<br/>proposes"] --> L["limits<br/>torque, speed, rate"]
    L --> S{"shield:<br/>still safe after<br/>this command?"}
    S -- yes --> M["motor"]
    S -- no --> B["backup controller<br/>brake or PD"] --> M
    W["watchdog"] -.->|"program blocked"| X["power off"]
    E["emergency stop<br/>a real button"] -.-> X
```

| Layer | Protects against | Depends on the software? |
|---|---|---|
| emergency stop that cuts motor power | everything | **no** |
| fuse, current limit, mechanical stops | short circuit, blocked motor | no |
| watchdog | frozen program | a little |
| shield | dangerous commands | yes, but simple |
| penalty in the reward | bad habits | yes, and only **after** learning |

**Rule 2.** A penalty in the reward is not a safety system. The agent must first make the mistake to learn from it.

## 2. The shield: braking distance

**Question at each step:** "If I accept this command, can I still stop before the wall?"

```
braking distance = v² / (2 × a_max)
```

**Example.** v = 1, a_max = 2: 1/(4) = **0.25**. The axis is at 0.80 and the stop at 1.00. Only 0.20 remains, so it is already too late. The shield had to act at 0.75.

**Algorithm in words:**

1. Use the model to compute the next position and speed with the proposed command.
2. Add the braking distance.
3. If the sum passes the limit **and** the axis moves toward the wall, replace the command by full braking.
4. Otherwise, accept the command.

Keep a margin for the delay: distance lost = v × delay. With v = 1 and 50 ms, add **0.05**.

**Real result.** The axis of [16](16-control-and-rl.md), 4,000 training episodes, 5 seeds:

| Training | Hits against the end stops, per seed | Final cost |
|---|---|---|
| no shield | 1,292 to 1,397 | 3.14 |
| with shield | **0, 0, 0, 0, 0** | 2.98 |

**Read it:** more than 1,300 shocks would damage real mechanics. The shield removed all of them, and the final quality is about the same. Here the model is perfect, so a real axis needs margins.

**Which action do you learn from?** Use the command that really reached the motor, or keep the proposed one and treat the shield as part of the environment. The result above uses the second choice. Pick one and write it down.

## 3. Smooth commands

| Problem | Repair | Price |
|---|---|---|
| command jumps from −1 to +1 | limit the change per step | slower reaction |
| noisy command | low-pass filter: y ← y + β·(u − y) | delay |
| the policy likes to jump | penalty on (command − previous)² | one more weight to tune |

**Example.** Filter with β = 0.3, y = 0, command 1: y = 0.3, then 0.51, then 0.66. It needs several steps to follow.

**Rule 3.** If you filter or limit on the robot, do the same in the simulator. Also give the previous command to the policy. Otherwise you add a hidden delay ([16](16-control-and-rl.md), section 5).

## 4. Sensors do not show everything

**Definition.** When the measurement is not the full state, the problem is a **POMDP** (partially observable).

| Missing | Repair |
|---|---|
| velocity | difference of two positions, filtered |
| tilt angle | gyroscope + accelerometer, fused |
| load, friction | a short history of measurements and commands |

**Sensor fusion, the complementary filter.** The gyroscope is smooth but drifts. The accelerometer does not drift but is noisy. Trust the first for fast changes and the second for slow ones:

```
angle ← 0.98 × (angle + gyro × dt) + 0.02 × accelerometer angle
```

**Example.** Angle 10°, gyro 5°/s, dt = 0.01 s, accelerometer 12°: 0.98 × 10.05 + 0.02 × 12 = 9.849 + 0.24 = **10.09°**.

It is again "old + step × (target − old)" of [0a](../0-prerequisites/0a-maths-for-rl.md), section 8.

## 5. From simulation to the robot, step by step

```mermaid
flowchart TD
    A["1 simulation, many seeds"] --> B["2 simulation + delay + noise<br/>+ wrong parameters"]
    B --> C["3 code on the chip,<br/>simulated sensors"]
    C --> D["4 robot, motor power off:<br/>read what it would do"]
    D --> E["5 robot held or suspended,<br/>20% power"]
    E --> F["6 free, 50% power, short"]
    F --> G["7 full power"]
    C -->|"fail"| A
    D -->|"wrong sign"| C
    E -->|"fail"| B
```

**Rule 4.** Never skip step 4. Move the robot by hand and read the command. It must push **against** the error. A wrong sign is the most common dangerous bug.

**Step 3** is called *hardware in the loop*: the chip is real, the physics is simulated.

## 6. Learning directly on the robot

It is possible. Smith et al. (2022) taught a quadruped to walk in about 20 minutes in the real world. You need:

1. an algorithm that reuses data (SAC family, [13](../3-beyond-tables/13-ppo-sac.md));
2. a good low-level controller under the policy (PD on each joint);
3. a shield, and automatic return to the start;
4. a saved policy every few minutes.

**Budget example.** 20,000 Q-learning episodes of 4 s = 80,000 s ≈ **22 hours** of motion. For a small motor axis this is realistic over a few days, but first measure heating and wear.

The other road: Eschmann et al. (2023) train a quadrotor policy in simulation in 18 seconds on a laptop, and run it on the microcontroller of a Crazyflie.

## 7. Log like an engineer

| Save | Why |
|---|---|
| time in microseconds | to see delay and jitter |
| raw and scaled sensors | to find scaling errors |
| proposed command **and** applied command | to see when the shield acts |
| policy version, battery voltage | to explain "it worked yesterday" |

**Rule 5.** Count how often the shield acts. Often = the policy is bad or the limits are too strict. Never = check that the shield works.

## 8. ROS 2 for RL people

| ROS 2 word | Meaning | RL twin |
|---|---|---|
| node | one program | agent, or environment |
| topic | continuous messages | observations, commands |
| service | question and answer | `reset` |
| timer | fixed period | `step` |

**Where to put what:**

- fast loops (1 kHz current, 100 to 500 Hz balance) → microcontroller;
- slow decisions (10 to 50 Hz) → Linux computer with ROS 2;
- **micro-ROS** connects the two: the microcontroller appears as a ROS 2 node. Its site lists ESP32 and STM32 boards.

**Trap.** A message on a network has no guaranteed arrival time. Never close a fast loop over WiFi. If no command arrives for 100 ms, the microcontroller must stop alone.

## 9. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | braking distance | section 2 gives 0.25 |
| 2 | the shield in simulation | random policy, 10,000 steps: 0 hits |
| 3 | a delay without margin, then with margin | hits appear, then disappear |
| 4 | complementary filter | section 4 gives 10.09 |
| 5 | timeout: stop sending commands | motor off in less than 100 ms |
| 6 | the checklist of section 5 | write the date of each step |

## 10. Check yourself

1. v = 2, a_max = 4, delay 0.1 s. At what distance must you brake?
2. Why is an emergency stop in software not enough?
3. The robot works, then shakes when the battery is low. Two hypotheses?

<details><summary>Answers</summary>

1. 4/8 = 0.5, plus 2 × 0.1 = 0.2: **0.7**.
2. If the program is blocked, the software stop is blocked too.
3. Less voltage gives less torque, so the policy meets an unknown machine. Or the voltage drop disturbs the sensors or resets the chip. The log decides.
</details>

**Sources:** [Dulac-Arnold et al., 2019, challenges of real-world RL](https://arxiv.org/abs/1904.12901) · [Alshiekh et al., 2017, shielding](https://arxiv.org/abs/1708.08611) · [Smith et al., 2022](https://arxiv.org/abs/2208.07860) · [Eschmann et al., 2023](https://arxiv.org/abs/2311.13081) (abstracts) · [micro-ROS hardware](https://micro.ros.org/docs/overview/hardware) · results: own simulation

**Next:** [20 — Build projects](20-build-projects.md)
