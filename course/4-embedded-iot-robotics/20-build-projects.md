# 20 — Build projects

> **Use:** three real projects, from easy to hard. You design and write everything. This page says what "finished" means.
> **Start after** the MountainCar report.

```mermaid
flowchart LR
    M["MountainCar<br/>report"] --> A["A: policy on a chip"]
    A --> B["B: motor axis"]
    A --> C["C: solar node"]
    B --> D["D: balancing robot"]
```

**Common rule.** Each project has a baseline without RL. If RL does not beat it, write that. It is a valid result.

## Project A: your MountainCar policy on a chip

**Parts:** one ESP32 or STM32 board, one USB cable. **Theory:** [17](17-policy-on-microcontroller.md).

```mermaid
sequenceDiagram
    participant PC as PC: simulator
    participant C as Chip: policy
    loop every step
        PC->>C: position, velocity
        C->>PC: action
    end
```

| Stage | Finished when |
|---|---|
| A1 table as constant | 144 bytes in flash, read back correctly |
| A2 protocol | start byte, data, checksum; a corrupted message is refused |
| A3 golden vectors | 100% identical actions |
| A4 closed loop | same return as on the PC, on the same 100 starts |
| A5 time | worst case of 10,000 decisions measured |
| A6 size | a table: full Q-table, 1 byte, 2 bits |

**What you learn:** embedded testing, integer arithmetic, hardware in the loop. This can become a good extra section for your report.

## Project B: a motor axis that learns

**Parts:** DC motor with encoder, H-bridge, STM32 or ESP32, 12 V supply **with current limit**, end switches, a power switch you can reach. **Theory:** [16](16-control-and-rl.md), [19](19-safe-rl-on-hardware.md).

| Stage | Finished when |
|---|---|
| B1 measure | dead zone, maximum speed, and friction k from a free stop ([14](../3-beyond-tables/14-sim-to-real.md), section 4) |
| B2 simulate | simulated and real step responses on one graph |
| B3 PD | tuned on the real axis; cost noted over 20 runs |
| B4 shield | random commands for 5 minutes, 0 contact with the switches |
| B5 Q-learning in simulation | 5 seeds, with the measured delay |
| B6 transfer | same 20 runs as B3 |
| B7 disturb | add a weight; test PD and RL again, without retuning |

**Question of the project:** in B7, who loses less, and why?

## Project C: a solar node that manages its energy

**Parts:** ESP32, small solar panel, battery with protection and charger, one sensor, current measurement (INA219 or similar). **Server:** your ThingsBoard. **Theory:** [18](18-rl-for-iot.md).

| Stage | Finished when |
|---|---|
| C1 energy table | measured energy of one measurement, one message, one hour of sleep |
| C2 two weeks of logs | battery, light, action, reward, every hour |
| C3 simulator | it reproduces the battery curve of a day that it has not seen |
| C4 hand rule | running on the node; dead hours counted |
| C5 Q-learning in the simulator | beats C4 in simulation, on the same weather |
| C6 two nodes side by side | hand rule and RL, same place, same two weeks |
| C7 update | signed policy, return to the old one tested |

**Battery safety.** Use a protected lithium cell and a suitable charger module. Do not charge below 0 °C or leave a home-made charger unattended.

## Project D: a balancing robot

**Parts:** two gear motors with encoders, IMU, STM32 or ESP32, battery, frame. **Theory:** all of Part 4, plus [13](../3-beyond-tables/13-ppo-sac.md) and [14](../3-beyond-tables/14-sim-to-real.md).

| Stage | Finished when |
|---|---|
| D1 angle | complementary filter, correct to about 1° on a protractor |
| D2 PD balance | stands for 60 s; this is your baseline |
| D3 model | mass, height of the centre of mass, wheel radius, delay: in MuJoCo |
| D4 RL in simulation | stands with randomized mass and delay, 5 seeds |
| D5 chip | int8 or float network; worst time below 20% of the period |
| D6 steps 4 to 7 of [19](19-safe-rl-on-hardware.md), section 5 | each step dated |
| D7 gap study | simulation against robot: standing time, over 20 trials each |

D7 is a precise research topic: "Which randomization reduces the reality gap of a low-cost balancing robot?"

## How to present a project

1. One photo or one video.
2. One figure: RL against baseline, with the spread over the trials.
3. One table: size, worst-case time, energy.
4. What failed, and what you understood from it.

**Next:** project E, a secure node that adapts: [22](../5-security-and-projects/22-from-course-to-projects.md), section 7.

**Back:** [Part 4](README.md) · [course map](../README.md)
