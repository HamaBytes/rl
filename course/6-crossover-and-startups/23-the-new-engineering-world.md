# 23 — The new engineering world: where RL meets embedded, IoT and security

> **Question:** what is changing in the world that creates work, and companies, for an engineer who knows RL, embedded systems and security?
> **You need:** nothing for sections 1 to 3. Section 4 links to [17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md), [18](../4-embedded-iot-robotics/18-rl-for-iot.md), [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md) and [21](../5-security-and-projects/21-rl-for-cybersecurity.md).
> **Labels:** FACT = checked in a source listed at the end (web search, 23 Dec 2026). OPINION = this course's judgment.

## 1. Six forces

Each force is a fact with a date. Read the last two columns: they say where RL helps and where it does not.

| # | Force | FACT | What it creates | RL fits | RL does not fit |
|---|---|---|---|---|---|
| 1 | Attacks reach physical machines | Jan 2024, Lviv: the FrostyGoop malware sent Modbus commands to heating controllers. About 600 apartment buildings lost heating for about two days, in winter. | monitoring of industrial networks, gateways that refuse dangerous commands | ranking alerts from an engineer's feedback (bandit, [21](../5-security-and-projects/21-rl-for-cybersecurity.md) §2) | blocking a known bad command: a rule does it |
| 2 | Laws make security mandatory | NIS2 applies since 18 Oct 2024 (energy, now with district heating; manufacturing). Cyber Resilience Act: reporting of exploited vulnerabilities since 11 Sep 2026, main duties from 11 Dec 2027, fines up to €15 million or 2.5% of world turnover. Machinery Regulation from 20 Jan 2027: covers cybersecurity and safety parts that learn. AI Act: high-risk duties for AI inside machines moved to 2 Aug 2028 (Regulation 2026/1744). | logging, secure updates, test evidence, compliance tools | little directly. A learning product must itself log and prove its decisions | paperwork, software bills of materials |
| 3 | AI moves onto the chip | Dec 2024: STM32N6, a microcontroller with its own neural accelerator (vendor claim: 600 GOPS, a peak number) | policies that run on the device: private, fast, low energy | small policies trained off the chip ([17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md)) | training a large network on the chip |
| 4 | Energy becomes a control problem | Google/DeepMind 2016: ML cut data-centre **cooling** energy by 40%. In 2018 it controlled the cooling directly, under operator supervision. ORNL field test, 2024: RL control of a test building's HVAC used less energy than the ASHRAE Guideline 36 rules. A 2025 review of 104 papers: real-building tests are still few, and savings vary. | retrofit controllers, flexible loads, batteries | many repeated decisions, plus a simulator or a long history | when rules or model predictive control (MPC) already get most of the gain |
| 5 | Robots and drones leave the lab | Nature 2023: Swift, a drone trained with deep RL, beat human racing champions. It adapted worse than humans when conditions changed, for example the light. | agile control, robust control, safety cases | agile control, a learned correction on top of PID ([16](../4-embedded-iot-robotics/16-control-and-rl.md)) | a safety function alone: it needs a shield ([19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md)) |
| 6 | Cyber defence trained in gyms | since 2021: the public CAGE challenges train defender agents in the CybORG simulator. Still research. | training ranges, benchmarks | research, training of defenders | autonomous response in a real plant, today |

**How to read a fact.** "40%" is cooling energy, not the whole data centre. "600 GOPS" is a vendor's peak value. A law's date can move: the AI Act's moved in 2026. Check the source before you repeat a number.

## 2. The crossover map

```mermaid
flowchart TD
    RL["RL<br/>decide under uncertainty"] --> RE["RL × embedded<br/>a policy that runs on a chip, on time"]
    EM["Embedded / IoT<br/>real time, energy, protocols"] --> RE
    RL --> RS["RL × security<br/>learning against an adversary,<br/>attacks on the learner"]
    SE["Security<br/>threats, OT protocols, proof"] --> RS
    EM --> ES["embedded × security<br/>secure boot, updates, protocols"]
    SE --> ES
    RE --> C["All three: a device that learns,<br/>defends itself or a plant,<br/>inside a shield, with proof"]
    RS --> C
    ES --> C
```

| Overlap | What it means | Example | Chapters |
|---|---|---|---|
| RL × embedded | the policy must fit in memory and finish before the next period | a drone correction running on the flight MCU | [16](../4-embedded-iot-robotics/16-control-and-rl.md), [17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md) |
| RL × security | the "environment" fights back, and can poison the learner | alert triage, channel choice against a jammer | [21](../5-security-and-projects/21-rl-for-cybersecurity.md) |
| embedded × security | classic Modbus TCP obeys any command from anyone who can reach the device. FrostyGoop used exactly that. | a gateway that checks each write | [18](../4-embedded-iot-robotics/18-rl-for-iot.md) §7 |
| all three | learn, stay inside a shield, log every decision | project E: a secure node that adapts | [22](../5-security-and-projects/22-from-course-to-projects.md) §7 |

**OPINION.** Few people master all three circles. Two circles make you useful. Three circles plus one real customer problem make a company possible.

## 3. The engineer the new world needs

A T shape: one deep skill, and working knowledge of the others. The last column says how to prove each one, using the levels of [22](../5-security-and-projects/22-from-course-to-projects.md) §1.

| Skill | Why now | Where in this course | Proof |
|---|---|---|---|
| RL, deep | decisions under uncertainty, everywhere | Parts 1 to 3 | MountainCar at level 4: 10 seeds, baseline, failures |
| Embedded, real time | AI moves onto the chip (force 3) | [17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md) | a policy measured on a board: time and memory |
| Security basics: threat model, OT protocols | forces 1 and 2 | [18](../4-embedded-iot-robotics/18-rl-for-iot.md) §7, [21](../5-security-and-projects/21-rl-for-cybersecurity.md) | a replayed attack, blocked and logged |
| Safety: shields, logs | Machinery Regulation, robots (forces 2, 5) | [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md) | a shield that never lets a test command through |
| Honest evaluation | "40%" claims everywhere | [07](../1-foundations/07-evaluation.md), [09j](../2-mountaincar-paper/09j-reading-curves-convergence.md) | intervals, baselines, seeds |
| Reading a law | dates and scope decide who must buy | this page, §1 | a one-page summary of one law, with its dates |
| Customer discovery | 42% of failed startups found no market need ([24](24-from-idea-to-startup.md)) | [24](24-from-idea-to-startup.md) | 10 interview notes |

## 4. Traps

| Trap | Example | Defence |
|---|---|---|
| RL everywhere | RL for a rule like "never write a setpoint above 90 °C" | always a baseline without RL ([22](../5-security-and-projects/22-from-course-to-projects.md) §3, question 2) |
| a press release as a result | "AI cuts energy by 40%" | ask: 40% of what, measured how, against which baseline? |
| a vendor number as a measure | 600 GOPS | measure your own model on the board ([17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md) §5) |
| an old date for a law | AI Act high-risk "Aug 2026" | check the Official Journal, or a source dated after the last change |
| a demo as a deployment | Swift wins races, then struggles in new light | test outside the training conditions ([14](../3-beyond-tables/14-sim-to-real.md)) |

## 5. Check yourself

1. Which force creates demand without anyone wanting RL?
2. Why is "40% energy saved" not a fair summary of the 2016 Google result?
3. FrostyGoop worked because of a property of classic Modbus. Which one?
4. Give one place where RL is a good fit for energy, and one where it is not.
5. Which law comes first for a robot maker selling in the EU, and from what date?

<details><summary>Answers</summary>

1. Force 2, the laws: companies must log, report and update, whether or not they use RL.
2. It was 40% of the **cooling** energy, not of the whole data centre.
3. It accepts commands from anyone who can reach the device, with no authentication.
4. Good fit: many repeated decisions with a simulator or a long history, for example HVAC set-points. Poor fit: when rules or MPC already capture most of the gain.
5. The Machinery Regulation, from 20 Jan 2027. The AI Act's high-risk duties for AI inside machines come later, on 2 Aug 2028.

</details>

## Sources

Found by web search on 23 Dec 2026. Check them again before you quote them in a report.

- FrostyGoop: [Dragos intelligence brief, July 2024](https://hub.dragos.com/hubfs/Reports/Dragos-FrostyGoop-ICS-Malware-Intel-Brief-0724_.pdf) · [TechCrunch, 23 Jul 2024](https://techcrunch.com/2024/07/23/hackers-shut-down-heating-in-ukrainian-city-with-malware-researchers-say/)
- NIS2: [trade.gov summary](https://www.trade.gov/market-intelligence/eu-cybersecurity-nis2-directive-be-transposed-national-law-october-2024)
- Cyber Resilience Act reporting: [European Commission](https://digital-strategy.ec.europa.eu/en/policies/cra-reporting) · [CMS law update](https://cms.law/en/int/legal-updates/ready-respond-report-the-cyber-resilience-act-s-reporting-regime-is-here)
- Machinery Regulation 2023/1230: [EU-OSHA](https://osha.europa.eu/en/legislation/directive/regulation-20231230eu-machinery) · [Baker McKenzie](https://www.bakermckenzie.com/en/insights/machinery-regulation)
- AI Act Digital Omnibus: [AI Act Explorer](https://artificialintelligenceact.eu/ai-act-explorer/digital-omnibus/) · [Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/)
- STM32N6: [CNX Software, 13 Dec 2024](https://www.cnx-software.com/2024/12/13/stmicro-releases-stm32n6-cortex-m55-mcu-series-with-in-house-npu-and-dedicated-computer-vision-pipeline/)
- Data-centre cooling: [DeepMind, 2016](https://deepmind.google/discover/blog/deepmind-ai-reduces-google-data-centre-cooling-bill-by-40/) · [Google, 2018](https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/safety-first-ai-autonomous-data-center-cooling-and-industrial-control/)
- Buildings: [ORNL, Energy and Buildings 2024](https://ornl.gov/publication/energy-performance-evaluation-ashrae-guideline-36-control-and-reinforcement-learning) · [review of 104 papers, arXiv 2503.05022](https://arxiv.org/abs/2503.05022)
- Swift: [Kaufmann et al., Nature 620, 2023](https://doi.org/10.1038/s41586-023-06419-4) · [CORDIS summary](https://cordis.europa.eu/article/id/447115-ai-flies-drone-like-a-champ)
- CAGE / CybORG: [CAGE challenge 1](https://github.com/cage-challenge/cage-challenge-1) · [Kiely et al., arXiv 2309.07388](https://arxiv.org/abs/2309.07388)

**Next:** [24 — From idea to startup](24-from-idea-to-startup.md) · **Back:** [Part 6](README.md)
