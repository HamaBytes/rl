# Roadmap

*Rewritten on 17 Dec 2026. The date of 28 Dec is still to be confirmed with Mme Ben Smida. Durations are estimates.*

```mermaid
flowchart LR
    A["17-19 Dec<br/>agent + tests"] --> B["20-21 Dec<br/>Table II runs"]
    B --> C["22-23 Dec<br/>improvement A, analysis"]
    C --> D["24-26 Dec<br/>report"]
    D --> E["27 Dec<br/>margin"]
    E --> F["28 Dec<br/>submit"]
    F --> G["then Parts 3 and 4"]
```

## Phase 1: the project

Already further than this? Skip to your stage. The results folder contains one training CSV, from 9 Dec.

| Dates | Do | Read | Finished when |
|---|---|---|---|
| Thu 17 | physics and theory; write your choices (decay, score, budget, seeds) and hypotheses in `notes.md` | [0b](0-prerequisites/0b-physics-mechanics.md), [09b](2-mountaincar-paper/09b-theory-for-the-project.md) §1-4 | you can write the update from memory |
| Fri 18 | grid, agent, training loop, CSV | [08](2-mountaincar-paper/08-discretization-tile-coding.md), [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §1-3 | the tests pass; 5,000 episodes leave −200 |
| Sat 19 | greedy evaluator, runner over seeds | [06](1-foundations/06-evaluation.md) | one command = one configuration, 10 seeds |
| Sat 19, night | **start E1**: 5 configurations × 10 seeds | [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §4-7 | about 5 h on one core, to verify with one run |
| Sun 20 - Mon 21 | curves A, B, C; comparison with the paper | [09j](2-mountaincar-paper/09j-reading-curves-convergence.md) | one table and three figures |
| Tue 22 | shaping + tests, start E4 | [09d](2-mountaincar-paper/09d-reward-shaping.md) | 30 runs finished |
| Wed 23 | verdict of each hypothesis; tile coding **only if all is done** | [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §8 | numbers and one sentence of theory each |
| Thu 24 - Sat 26 | report in French | [09f](2-mountaincar-paper/09f-report-and-defence.md) | complete PDF |
| Sun 27 | reread, checklist, oral practice | [09f](2-mountaincar-paper/09f-report-and-defence.md) §3-4 | every number traced to a CSV |

**Late? Cut in this order:** tile coding, bins sweep, long budget runs. **Never cut** the seeds, the greedy evaluation or the three report days.

**Compute rule.** Use 2 or 3 processes, not 12. On 17 Dec, 12 training processes filled the RAM and slowed PyCharm down.

## Phase 2: after the project

| Order | Chapters | Build | Estimate |
|---|---|---|---|
| 1 | [17](4-embedded-iot-robotics/17-policy-on-microcontroller.md) | project A: your policy on a chip | 1 week |
| 2 | [16](4-embedded-iot-robotics/16-control-and-rl.md), [19](4-embedded-iot-robotics/19-safe-rl-on-hardware.md) | project B: motor axis, first in simulation | 3 to 4 weeks |
| 3 | [18](4-embedded-iot-robotics/18-rl-for-iot.md) | project C: solar node; start logging early | 1 week + logs |
| 4 | [0c](0-prerequisites/0c-maths-for-neural-networks.md), 10 to 13 | the practicals of each chapter | 1 to 2 weeks each |
| 5 | [14](3-beyond-tables/14-sim-to-real.md) | project D: balancing robot | several months |
| 6 | [09i](2-mountaincar-paper/09i-next-level-paper.md) | a stronger version of the paper | if you want to publish |

Hardware comes before deep learning on purpose: your embedded skills already support it, and it uses only tables.

## Open questions for Mme Ben Smida

1. Exact date, and length of the report?
2. Alone or in a group?
3. Does "cumulative reward" mean per episode or over all training? ([09j](2-mountaincar-paper/09j-reading-curves-convergence.md), section 1)
