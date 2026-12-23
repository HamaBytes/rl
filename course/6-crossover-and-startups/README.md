# Part 6 — Crossover and startups: RL × embedded/IoT × security

> **Goal:** carry what you learn in Parts 1 to 5 into a company: find the forces that create demand, learn the startup method, and choose a first idea with evidence.
> **When:** after the MountainCar report. Nothing here is needed for the report.
> **Rule:** you write all the code. These pages explain, plan and judge. Numbers marked OPINION or "illustrative" are not market data.

```mermaid
flowchart LR
    F["23 Forces<br/>what is changing"] --> M["24 Method<br/>job, MVP, money"]
    M --> I["25 Ideas<br/>scores, verdict, plan"]
    I --> P["Your 12 months"]
    P -.-> F
```

## 1. Reading order

| # | Page | You can then |
|---|---|---|
| 23 | [The new engineering world](23-the-new-engineering-world.md) | name six forces with dates, and say where RL fits and where it does not |
| 24 | [From idea to startup](24-from-idea-to-startup.md) | write a job statement, design an MVP, compute LTV, CAC and break-even by hand |
| 25 | [Idea bank and council verdict](25-idea-bank.md) | defend the choice of a first startup and its 12-week plan |

**Before Part 6:** [22](../5-security-and-projects/22-from-course-to-projects.md) §2-4 (how to find and choose a project).

## 2. Your 12 months (OPINION)

Two tracks at the same time: one proves you can build, the other proves someone wants it.

| Months | Technical track (courses) | Company track (Part 6) | Proof at the end |
|---|---|---|---|
| 1 | finish the report; Part 3 ([10](../3-beyond-tables/10-beyond-tables.md), [11](../3-beyond-tables/11-dqn.md)) | 10 conversations ([25](25-idea-bank.md) §6) | interview notes; MountainCar at level 4 |
| 2-3 | [17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md), [18](../4-embedded-iot-robotics/18-rl-for-iot.md), [21](../5-security-and-projects/21-rl-for-cybersecurity.md) | simulated plant, monitor layer, evidence log | demo video; first letter of intent or a pivot |
| 4-6 | project E: anti-jamming bandit on a board ([22](../5-security-and-projects/22-from-course-to-projects.md) §7) | 1 pilot in monitor mode with an integrator | measured result, written like a paper |
| 7-9 | [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md), [14](../3-beyond-tables/14-sim-to-real.md) | layer 3 (bandit ranker) on the pilot's real flags | ranker vs baseline, with intervals |
| 10-12 | [12](../3-beyond-tables/12-policy-gradients.md), [13](../3-beyond-tables/13-ppo-sac.md) if a project needs them | first paying customer, or a written pivot | a decision backed by numbers |

## 3. Three rules for this part

1. **Buyer before algorithm.** Name who pays, and why now, before you choose a method.
2. **RL is an upgrade, not the pitch.** Sell the job done; use RL where the world changes or fights back.
3. **Every fact has a date and a source.** Laws, prices and records change: [23](23-the-new-engineering-world.md) shows how.

**Back:** [course map](../README.md) · [roadmap](../ROADMAP.md)
