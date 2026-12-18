# 14 — Sim-to-real

> **Question:** why does a policy that is perfect in simulation fail on the robot, and what can you do?
> **You need:** [0b](../0-prerequisites/0b-physics-mechanics.md), sections 6 to 8 · [13](13-ppo-sac.md).

## 1. Why train in simulation?

| On the real robot | In simulation |
|---|---|
| real time: 1 hour = 1 hour | much faster, many copies |
| a fall breaks parts | a fall costs nothing |
| someone must reset it | automatic reset |
| the physics is true | the physics is **approximately** true |

**Definition.** The **reality gap** is the difference between the simulator and the world. A policy learns to exploit its simulator, errors included.

## 2. Where the gap comes from

| Source | Example | First remedy |
|---|---|---|
| mass, inertia, friction | battery 200 g heavier | measure, then randomize |
| motors | dead zone, less torque at high speed | motor model from tests |
| time | 20 ms delay, jitter | simulate the delay ([16](../4-embedded-iot-robotics/16-control-and-rl.md)) |
| sensors | noise, offset, quantization | add them in simulation |
| contacts | slipping, bouncing | randomize friction |

## 3. The toolbox

```mermaid
flowchart TD
    A["1 Measure the robot<br/>system identification"] --> B["2 Correct the simulator<br/>motors, delay, noise"]
    B --> C["3 Randomize what stays uncertain"]
    C --> D["4 Train and test on unseen parameters"]
    D --> E{"Works on the robot?"}
    E -- no --> F["compare the sensor logs:<br/>simulation against real"]
    F --> A
    E -- yes --> G["increase speed and load slowly"]
```

| Tool | In one sentence |
|---|---|
| **system identification** | apply a known command, record the motion, find the parameters that reproduce it |
| **domain randomization** | change masses, friction and delay at each episode, so that reality looks like one more variation |
| **learned motor model** | record commands and torques, train a small network to imitate the motor |
| **teacher-student** | a teacher sees everything in simulation; a student with real sensors imitates it |
| **adaptation (RMA)** | a second module guesses the current conditions from recent sensor history |

**Intuition for randomization.** If you only ever drive one car, another brake pedal surprises you. If you have driven 50 cars, a new one is no problem. But you drive none of them perfectly.

## 4. System identification by hand

A motor axis with viscous friction, power off. The speed falls from 1.0 to 0.5 rad/s in 1.4 s.

1. Viscous friction makes the speed decay as exp(−k·t).
2. Half remains when k × t = ln 2 = 0.693.
3. k = 0.693 / 1.4 = **0.5 per second**

One video or one encoder log gives you a parameter of your simulator.

## 5. Real result: randomization is not magic

SAC on Pendulum, 15,000 steps, 5 seeds. One group trains with the nominal pendulum. The other trains with mass and length drawn within ±40%. Then both are tested on other sizes.

![Test return against pendulum size, with and without randomization](../assets/14-randomization.png)

| Scale of mass **and** length | 0.6 | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|
| nominal training | −88 | −141 | −233 | −586 | −855 |
| randomized training | −80 | −143 | −203 | −567 | −811 |

**Read it:** the gain is small, and the seeds overlap. With this setup, randomization gives no clear benefit.

**Why? Think about the mechanics first.** At scale 1.4 the inertia m·L² is 1.4³ ≈ **2.7** times larger. The motor torque did not change. No training gives a motor more torque. The short budget of 15,000 steps can also play a role; this test does not separate the two causes.

**Rule 1.** Randomization helps against **uncertainty**. It cannot repair a robot that is too weak. Compute the required torque before you train.

**Rule 2.** Wider ranges make the policy more careful, hence slower. Randomize what you could not measure, in the range you could not exclude.

## 6. Design a reward for a real robot

Example: a self-balancing robot.

| Term | Sign | Purpose | How it can be hacked |
|---|---|---|---|
| alive at each step | + | stay up | stands still for ever |
| tilt² | − | stay vertical | – |
| speed error² | − | follow the command | – |
| (command − previous command)² | − | smooth motors | weight too large: the robot hardly reacts |
| fall | − large, `terminated` | avoid falls | without the alive term, it may fall early to escape the other costs |

**Rule 3.** Write down how each term can be hacked **before** training.

## 7. Simulators

| Tool | Use it when |
|---|---|
| Gymnasium classic control | you learn algorithms |
| MuJoCo | joints and contacts on a normal computer; start here |
| MuJoCo Playground | parallel simulation on a GPU |
| Isaac Lab | humanoids, large scale. Its documentation recommends 32 GB of RAM and 16 GB of GPU memory, more than an RTX 2060 has |
| Gazebo + ROS 2 | you test the whole robot software, not only a policy |

## 8. Build it yourself

1. Train SAC on Pendulum at the nominal size. Reference: about −141.
2. Test it, without retraining, at scales 0.6 to 1.6. Draw the curve.
3. Change **only the mass** (then inertia and gravity torque grow in the same proportion). Predict the curve first.
4. Add a delay of 1 step, then 2. Which hurts more: 20% more mass or 2 steps of delay?
5. Train with the random delay. Test again.

## 9. Check yourself

1. Name four sources of the reality gap.
2. Speed falls by half in 0.7 s. Friction constant k?
3. Your policy shakes the motors at high frequency. Two remedies?

<details><summary>Answers</summary>

1. Any four lines of section 2.
2. 0.693 / 0.7 ≈ 1 per second.
3. Penalize the change of command in the reward, and limit its rate on the robot. Also check that the simulator contains the delay and the sensor noise.
</details>

**Sources:** [Tobin et al., 2017, domain randomization](https://arxiv.org/abs/1703.06907) · [Peng et al., 2017, dynamics randomization](https://arxiv.org/abs/1710.06537) · [Hwangbo et al., 2019, learned actuator model](https://arxiv.org/abs/1901.08652) · [Kumar et al., 2021, RMA](https://arxiv.org/abs/2107.04034) · [MuJoCo Playground](https://arxiv.org/abs/2502.08844) · [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/release/3.0.0/source/setup/installation/index.html) (search summary) · results measured with Stable-Baselines3 2.9.2

**Next:** [15 — Reading list](15-reading-and-research.md), or go straight to [Part 4](../4-embedded-iot-robotics/README.md)
