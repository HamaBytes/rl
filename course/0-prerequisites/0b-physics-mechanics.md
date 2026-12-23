# 0b — Physics and mechanics for robots, from zero

> **Question:** what makes a car, a pendulum or a motor move, and how does a simulator compute it?
> **You need:** [0a](0a-maths-for-rl.md), sections 2 to 4.
> **Goal:** read the MountainCar equations and understand every term.

## 1. Position, velocity, acceleration

| Quantity | Symbol | Meaning | Unit |
|---|---|---|---|
| position | x | where you are | m |
| velocity | v | how fast the position changes | m/s |
| acceleration | a | how fast the velocity changes | m/s² |

**Rule 1.** Acceleration changes velocity. Velocity changes position. You never change the position directly.

```mermaid
flowchart LR
    F["force"] -->|"divide by mass"| A["acceleration"] -->|"× time, add"| V["velocity"] -->|"× time, add"| X["position"]
    X -->|"slope, spring"| F
```

**Example.** Start at rest. Accelerate at 2 m/s² for steps of 0.1 s:

| Step | v = v + 2 × 0.1 | x = x + v × 0.1 |
|---|---|---|
| 1 | 0.2 | 0.02 |
| 2 | 0.4 | 0.06 |
| 3 | 0.6 | 0.12 |

You just wrote a physics simulator. Gymnasium and MuJoCo use the same principle with better formulas. Updating v first and then using the **new** v for x is called *semi-implicit Euler*. MountainCar does exactly this.

**Velocity has a sign.** v > 0 goes right, v < 0 goes left. Speed is the size, |v|.

**Trap.** v = 0 does not mean "no force". A ball at the top of its flight has v = 0 and still falls.

## 2. Newton's law

```
F = m · a          so          a = F / m
```

- **F**: total force in newtons (N). **m**: mass in kg. **a**: acceleration.

**Example.** A 2 kg cart pushed with 6 N, with 2 N of friction against it: a = (6 − 2)/2 = **2 m/s²**.

**Rule 2.** Add all the forces with their signs first. Only the total counts.

| Force | Direction | Simple formula |
|---|---|---|
| weight | down | m × g, with g ≈ 9.81 m/s² |
| motor | you choose | limited by the motor |
| viscous friction | against the motion | −b × v |
| dry friction | against the motion | about constant; it blocks small commands |

## 3. On a slope

**Idea.** On a flat road, gravity does not push you sideways. On a steep slope, it pulls you down. Only the part of the weight along the slope moves the car.

```
pull along the slope = m · g · sin(angle)
```

| Angle | sin | Part of the weight that pulls you down |
|---|---|---|
| 0° | 0 | 0% |
| 30° | 0.5 | 50% |
| 90° | 1 | 100%: free fall |

**sin and cos in one minute.** Put a point on a circle of radius 1. cos(angle) is its horizontal position and sin(angle) its vertical position. Both stay between −1 and +1, and both repeat. Computers use **radians**: 180° = 3.14 rad.

## 4. The MountainCar equation, term by term

```
v' = v + (a − 1) × 0.001 − 0.0025 × cos(3x)
x' = x + v'
```

| Term | Physical meaning |
|---|---|
| v | inertia: the car keeps its speed |
| (a − 1) × 0.001 | engine: action 0 gives −0.001, action 1 gives 0, action 2 gives +0.001 |
| −0.0025 × cos(3x) | gravity on the hill |

The hill has the height sin(3x). Its steepness follows cos(3x), so gravity does too.

**Three more rules in the real code** (gymnasium 1.4.0, `mountain_car.py`, checked on 23 Dec 2026):

1. v' is clipped to [−0.07, 0.07]: the car has a top speed.
2. x' is clipped to [−1.2, 0.6].
3. If the car hits the left wall (x' = −1.2) while moving left, its velocity becomes 0. The wall absorbs the energy.

| Place | x | cos(3x) | Gravity per step | Who wins? |
|---|---|---|---|---|
| bottom of the valley | −0.524 | 0 | 0 | engine |
| right slope | 0 | 1 | −0.0025 | gravity, 2.5 times stronger |
| near the flag | 0.5 | 0.07 | −0.0002 | engine |

![The valley and the gravity along it, compared with the engine](../assets/01-valley-and-force.png)

**Read it:** where the blue curve leaves the orange band, the engine is too weak. The car cannot climb there without speed.

These numbers are per simulation step, not in metres and seconds. The task is a toy; the physics idea is real.

## 5. Energy: the idea that solves MountainCar

**Definition.** Energy = the ability to move or to climb.

| Energy | Formula | In words |
|---|---|---|
| kinetic | ½ m v² | because you move |
| potential | m g h | because you are high |
| mechanical | the sum of the two | what you can spend |

**Rule 3.** Without engine and friction, the sum stays constant. Going down changes height into speed. Going up changes speed into height.

**Example.** A ball falls from 1 m. m·g·h = ½·m·v², so v = √(2 × 9.81 × 1) = **4.4 m/s**. The mass cancels.

**Work** = force × distance. It is the energy you add.

- Push **in the direction of motion**: energy goes up.
- Push **against** the motion: energy goes down. That is braking.

**Why one push is not enough in MountainCar.** Use unit mass.

1. Potential energy here is U(x) = (0.0025/3) × sin(3x) = 0.000833 × sin(3x).
2. At the bottom: U = −0.000833. At the flag: U ≈ +0.000831.
3. Energy needed: 0.000831 + 0.000833 ≈ **0.00166**.
4. The engine pushes with 0.001 over the distance from bottom to flag, 0.5 + 0.524 = 1.024.
5. Energy received: 0.001 × 1.024 ≈ **0.00102**.

0.00102 < 0.00166, so a single run fails. The car needs about 0.00166 / 0.001 = **1.66** units of road with the engine pushing in the direction of motion. It only finds that length by going back and forth. This is how you push a child on a swing.

![Phase plane: always pushing right never arrives, pushing with the motion does](../assets/01-phase-plane.png)

**How to read a phase plane:** horizontal = position, vertical = velocity. One point = one full state. A spiral that grows means energy is growing.

**Rule 4.** "Push in the direction of motion" adds energy at every step. The shaping function of [09d](../2-mountaincar-paper/09d-reward-shaping.md) rewards exactly this.

## 6. Rotation: the same laws with other names

Robot joints and motors rotate. Every idea has a twin:

| Straight line | Rotation | Unit |
|---|---|---|
| position x | angle θ | rad |
| velocity v | angular velocity ω | rad/s |
| force F | torque τ = force × lever arm | N·m |
| mass m | moment of inertia J | kg·m² |
| F = m·a | τ = J × angular acceleration | |

**Torque example.** 10 N at the end of a 0.2 m arm gives 10 × 0.2 = **2 N·m**. A longer arm gives more torque: this is why a door handle is far from the hinge.

**Inertia example.** For a small mass at the end of a rod, J = m × L². Double the length and J becomes **4 times** larger.

**Pendulum.** Gravity gives a torque m × g × L × sin(θ), with θ measured from the vertical.

- Hanging down: gravity brings it back. This is **stable**.
- Standing up: gravity pushes it further away. This is **unstable**. A balancing robot lives here and must correct all the time.

## 7. Real motors

```mermaid
flowchart LR
    C["microcontroller"] -->|"PWM 0-100%"| D["driver<br/>H-bridge"] -->|"current"| M["DC motor"] -->|"torque"| G["gearbox"] --> L["load"]
    L -->|"encoder: angle"| C
```

| Fact | Consequence for your policy |
|---|---|
| torque is proportional to current | a limit on current is a limit on torque |
| a faster motor has less torque left | the same command does less at high speed |
| a gearbox of ratio N multiplies torque by about N and divides speed by N | you trade speed for force; losses reduce the gain |
| dry friction gives a **dead zone** | a 5% command may do nothing |
| play in the gears (*backlash*) | a change of direction acts late |
| battery voltage drops | the same PWM pushes less in the evening |

**Rule 5.** A simulator without these effects is too optimistic. The difference is the **reality gap** of [14](../3-beyond-tables/14-sim-to-real.md).

## 8. Time on a real system

| Word | Meaning | Example |
|---|---|---|
| sampling period dt | time between two decisions | 10 ms = 100 Hz |
| delay | time between measuring and acting | 20 ms |
| jitter | the period is not constant | 10 ms, then 13 ms |

**Example.** A robot moves at 1 m/s. With a delay of 50 ms it travels 1 × 0.05 = **5 cm** before its decision has any effect.

**Braking distance.** To stop from speed v with deceleration a, you need v²/(2a). Example: v = 1 m/s and a = 2 m/s² give **0.25 m**. At double speed you need **4 times** more. Chapter [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md) turns this into a safety rule.

## 9. Check yourself

1. A 0.5 kg robot, motor force 3 N, friction 1 N. Acceleration?
2. MountainCar: x = 0, v = 0, action "right". What is v' and which way does the car go?
3. Which action adds energy when v = −0.02?
4. You double the length of a pendulum with the same mass at the end. How does its inertia change?
5. Why can the car not simply push right for ever?

<details><summary>Answers</summary>

1. (3 − 1) / 0.5 = 4 m/s².
2. v' = 0 + 0.001 − 0.0025 × 1 = −0.0015. It goes left, down the slope, although the engine pushes right.
3. Action 0 (left): it pushes in the direction of motion.
4. Four times larger.
5. Over the distance to the flag the engine gives about 0.00102 of energy, and the climb costs 0.00166.
</details>

**Next:** [00 — Gymnasium](../1-foundations/00-gymnasium.md), then read [0c](0c-maths-for-neural-networks.md) before chapter 10.
