# Roadmap

*Rewritten on 17 Dec 2026. The date of 28 Dec is still to be confirmed with Mme Ben Smida. Durations are estimates.*

```mermaid
flowchart LR
    A["17-19 Dec<br/>agent + tests"] --> B["20-21 Dec<br/>Table II runs"]
    B --> C["22-23 Dec<br/>H1, H2, H3: verdicts"]
    C --> D["24-26 Dec<br/>report"]
    D --> E["27 Dec<br/>margin"]
    E --> F["28 Dec<br/>submit"]
    F --> G["then Parts 3, 4, 5, 6"]
```

## Phase 1: the project

Already further than this? Skip to your stage. The results folder contains one training CSV, from 9 Dec.

| Dates | Do | Read | Finished when |
|---|---|---|---|
| Thu 17 | concepts in the new order: one situation, then states, then values | [01](1-foundations/01-bandits.md), [02](1-foundations/02-states-markov-mdp.md), [03](1-foundations/03-values-bellman.md) | you answer their exercises without looking |
| Fri 18 | TD and Q-learning; then grid, agent, training loop, CSV | [05](1-foundations/05-td-prediction.md), [06](1-foundations/06-sarsa-q-learning.md), [08](2-mountaincar-paper/08-discretization-tile-coding.md) §1-3 | the tests pass; 5,000 episodes leave −200 |
| Sat 19 | write your choices (decay, score, budget, seeds) and hypotheses in `notes.md`; greedy evaluator, runner over seeds | [07](1-foundations/07-evaluation.md), [09b](2-mountaincar-paper/09b-theory-for-the-project.md) §1-4, [09k](2-mountaincar-paper/09k-schedule.md) ("decay") | one command = one configuration, 10 seeds |
| Sat 19, night | **start E1**: 5 configurations × 10 seeds | [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §4-7 | at most about 9 h on one process, about 3 h on three (speed measured on 17 Dec) |
| Sun 20 - Mon 21 | curves A, B, C; comparison with the paper; H1 (bins) runs at night | [09j](2-mountaincar-paper/09j-reading-curves-convergence.md) | one table and three figures |
| Tue 22 | H2 (α, ε) and H3 (γ): runs and figures | [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §5-6 | all the runs finished |
| Wed 23 | verdict of each hypothesis; shaping ([09d](2-mountaincar-paper/09d-reward-shaping.md)) **only if all is done** | [09c](2-mountaincar-paper/09c-architecture-roadmap-evaluation.md) §8 | numbers and one sentence of theory each |
| Thu 24 - Sat 26 | report in French | [09f](2-mountaincar-paper/09f-report-and-defence.md) | complete PDF |
| Sun 27 | reread, checklist, oral practice | [09f](2-mountaincar-paper/09f-report-and-defence.md) §3-4 | every number traced to a CSV |

**Order of the experiments.** H1 (bins), H2 (α, ε) and H3 (γ) come first. Shaping and tile coding start only when these three have an answer. Current state: `PROGRESS.md` at the root of the repository.

**Not needed before the report:** [03b](1-foundations/03b-dynamic-programming.md) and [04](1-foundations/04-monte-carlo.md). Read [06b](1-foundations/06b-convergence-and-choice.md), section 3, before you write about convergence.

**Every day, from now:** the one-hour block and the four-line log of [22](5-security-and-projects/22-from-course-to-projects.md), section 5.

**Late? Cut in this order:** shaping and tile coding, long budget runs, the number of values in each sweep. **Never cut** the seeds, the greedy evaluation or the three report days.

**Compute rule.** Use 2 or 3 processes, not 12. On 17 Dec, 12 training processes filled the RAM and slowed PyCharm down.

## Phase 2: after the project

| Order | Chapters | Build | Estimate |
|---|---|---|---|
| 0 | [03b](1-foundations/03b-dynamic-programming.md), [04](1-foundations/04-monte-carlo.md), [06b](1-foundations/06b-convergence-and-choice.md), [07c](1-foundations/07c-frozenlake-lab.md) | the foundations you skipped, with the FrozenLake lab | 1 week |
| 1 | [17](4-embedded-iot-robotics/17-policy-on-microcontroller.md) | project A: your policy on a chip | 1 week |
| 2 | [16](4-embedded-iot-robotics/16-control-and-rl.md), [19](4-embedded-iot-robotics/19-safe-rl-on-hardware.md) | project B: motor axis, first in simulation | 3 to 4 weeks |
| 3 | [18](4-embedded-iot-robotics/18-rl-for-iot.md) | project C: solar node; start logging early | 1 week + logs |
| 3b | [21](5-security-and-projects/21-rl-for-cybersecurity.md), [22](5-security-and-projects/22-from-course-to-projects.md) | the reacting jammer, then project E: a secure node that adapts | after project A |
| 4 | [0c](0-prerequisites/0c-maths-for-neural-networks.md), 10 to 13 | the practicals of each chapter | 1 to 2 weeks each |
| 5 | [14](3-beyond-tables/14-sim-to-real.md) | project D: balancing robot | several months |
| 6 | [09i](2-mountaincar-paper/09i-next-level-paper.md) | a stronger version of the paper | if you want to publish |
| 7 | [23](6-crossover-and-startups/23-the-new-engineering-world.md), [24](6-crossover-and-startups/24-from-idea-to-startup.md), [25](6-crossover-and-startups/25-idea-bank.md) | the 12-week plan of 25; it can run beside the projects | 12 weeks |

Hardware comes before deep learning on purpose: your embedded skills already support it, and it uses only tables.

## Open questions for Mme Ben Smida

1. Exact date, and length of the report?
2. Alone or in a group?
3. Does "cumulative reward" mean per episode or over all training? ([09j](2-mountaincar-paper/09j-reading-curves-convergence.md), section 1)
