# 13 — PPO and SAC

> **Question:** which two algorithms train most simulated robots, and which one should you pick?
> **You need:** [11](11-dqn.md), [12](12-policy-gradients.md). **Maths:** [0c](../0-prerequisites/0c-maths-for-neural-networks.md), sections 6 to 8.

## 1. PPO: take small, safe steps

**Problem.** The data comes from the **old** policy. If the new policy becomes very different, the data no longer describes it. One big step can ruin everything.

**Intuition.** You adjust a shower. Small turns, wait, check. A big turn burns you.

```
ratio = new probability of the action / old probability
```

- ratio 1: no change. ratio 1.2: 20% more likely.

**Rule 1.** PPO stops rewarding changes beyond ±20%.

```
objective = min( ratio × A ,  clip(ratio, 0.8, 1.2) × A )          A = advantage
```

![PPO objective for a good action and for a bad action](../assets/13-ppo-clip.png)

**Read it:** for a good action, the blue line becomes flat after 1.2. No gain, so no reason to go further. For a bad action, it is flat below 0.8.

| Case | Without clip | With clip | PPO keeps |
|---|---|---|---|
| good action, A = +2, ratio 1.5 | 3.0 | 2.4 | **2.4** |
| bad action, A = −1, ratio 0.5 | −0.5 | −0.8 | **−0.8** |

### GAE: how far should the advantage look?

It is the choice of [10](10-beyond-tables.md), section 1, as a knob λ. Compute it backward:

```
δ = r + γ·V(next) − V(now)
A = δ + γ·λ·(A of the next step)
```

λ = 0 trusts the critic. λ = 1 trusts the real rewards. The usual value is 0.95.

**Example.** δ = 1 then δ = 2 (last step), γ = 0.99, λ = 0.95. Last: A = 2. First: 1 + 0.9405 × 2 = **2.88**.

### The PPO loop

```mermaid
flowchart LR
    C["collect 1,000+ steps<br/>with the current policy"] --> G["advantages<br/>GAE"]
    G --> U["several passes<br/>of clipped updates"]
    U --> T["throw the data away"]
    T --> C
```

## 2. SAC: reuse everything, stay curious

| Idea | Why |
|---|---|
| replay buffer, as in DQN | each real second of robot time is used many times |
| entropy bonus | the robot keeps several good solutions open |
| two critics, keep the **smaller** value | against overestimation |
| tanh at the output | the command respects the motor limit |

```
goal = reward + (temperature × entropy)
```

- **temperature**: the price of curiosity. Most libraries adjust it automatically.

## 3. Which one?

```mermaid
flowchart TD
    Q{"Is one step of experience cheap?"} -- "yes: fast simulator,<br/>many copies" --> P["PPO"]
    Q -- "no: real robot,<br/>slow simulator" --> S["SAC"]
    S --> D{"Discrete actions?"}
    D -- yes --> N["DQN or PPO"]
    D -- no --> K["SAC or TD3"]
```

| | PPO | SAC |
|---|---|---|
| data | used for one round, then thrown away | reused from a buffer |
| samples needed | many | fewer |
| settings | forgiving | more sensitive to reward scale |
| typical use | legged robots with thousands of parallel simulations | learning with few samples |

## 4. Reference result

SAC on Pendulum-v1, 15,000 steps, two hidden layers of 64, 5 seeds: mean test return about **−141**. Training and tests took about 8 minutes per seed for two agents, on this machine's CPU.

Pendulum returns are negative costs: 0 is perfect. A return near −140 means it swings up and stays up. The remaining cost comes from the swing-up itself.

## 5. Build it yourself

1. **Use before you build.** Train SAC from Stable-Baselines3 on Pendulum. Watch a video. Check that you get about −140.
2. Change one thing: 5,000 steps instead of 15,000. Predict first.
3. Build GAE alone. Check the example of section 1 (2.88).
4. Build the clipped objective alone. Check the two lines of the table.
5. Only then build full PPO on CartPole, with 5 seeds.

| Trap | Effect |
|---|---|
| advantages not normalized | the step size depends on the reward scale |
| the old probability is recomputed after the update | the ratio is always 1 and nothing is clipped |
| a time-out treated as a real end | the critic learns wrong values |

## 6. Link with the paper

The paper proposes "TD3" for MountainCar-v0. TD3 needs continuous actions, so it belongs to `MountainCarContinuous-v0`. That environment costs 0.1 × action² per step and gives +100 at the flag. An agent can learn to do nothing, because it avoids the cost and never finds the +100.

## 7. Check yourself

1. Ratio 1.1, A = +3, limit 0.2. Objective?
2. Why does SAC need fewer samples than PPO?
3. You have one real robot and no simulator. PPO or SAC?

<details><summary>Answers</summary>

1. 3.3: the ratio is inside the limit, so nothing is clipped.
2. It reuses old experience from the buffer.
3. SAC, with strong safety limits ([19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md)).
</details>

**Sources:** [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438) · [SAC](https://arxiv.org/abs/1801.01290), [SAC with automatic temperature](https://arxiv.org/abs/1812.05905) · [TD3](https://arxiv.org/abs/1802.09477) · [Rudin et al., parallel simulation](https://arxiv.org/abs/2109.11978)

**Next:** [14 — Sim-to-real](14-sim-to-real.md)
