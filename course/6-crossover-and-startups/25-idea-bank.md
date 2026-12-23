# 25 — Idea bank and council verdict: choosing your first startup

> **Question:** of twelve ideas at the crossing of RL, embedded/IoT and security, which deserve your next 12 months, and what is the first step?
> **You need:** [23](23-the-new-engineering-world.md) (the forces) and [24](24-from-idea-to-startup.md) (the method).
> **How this page was made (23 Dec 2026).** The 12 ideas were judged by an "LLM council": five AI advisors, each with one way of thinking (contrarian, first principles, expansionist, outsider, executor). They answered independently, then reviewed each other's answers anonymously. The scores and the verdict below are **OPINION**, not market data. Your own customer conversations overrule them.

## 1. The twelve ideas

| # | Idea | Domain | Who pays? |
|---|---|---|---|
| 1 | OT alert-triage copilot: a contextual bandit ranks Modbus/OPC UA alerts using one engineer's feedback | industrial security | small utility or factory |
| 2 | Modbus "shield" gateway: refuses physically dangerous writes (out of range, too fast) | industrial security | heating or water operator |
| 3 | OT cyber-range gym: simulated plant with attacker and defender agents | industrial security | universities, trainers |
| 4 | Cyber Resilience Act kit for small IoT makers: SBOM, vulnerability intake, reporting, secure updates. **No RL.** | IoT security | small device makers |
| 5 | RL HVAC retrofit for small commercial buildings, shadow mode first | energy, buildings | building owners |
| 6 | Solar + battery scheduler on the MCU of off-grid sensor nodes | energy, IoT | node makers, farms |
| 7 | Demand-response agent for a small factory (shift pumps to cheap hours) | energy | factories |
| 8 | EV-charging scheduler for a depot or parking lot | energy | fleet operators |
| 9 | Landing that tolerates gusts: RL correction on top of PID, on the flight MCU | drones | drone makers |
| 10 | Traffic policy for a fleet of warehouse robots (multi-agent RL) | robots | warehouses |
| 11 | "Black box + shield" for learning robots: logs every ML safety decision, blocks unsafe commands | robots, safety | robot makers |
| 12 | Jamming-resilient channel hopping: a bandit on the MCU against an adaptive jammer | IoT security | industrial wireless makers |

## 2. Scores

Six criteria, 0 to 2 points each. The first two count **double**, because a company without a buyer is a hobby. Maximum: 16.

| Criterion | 0 | 2 |
|---|---|---|
| buyer pull (×2) | nobody is forced or in pain | a law or an attack pushes them to buy now |
| access (×2) | a student cannot reach the buyer or the data | reachable this month, through people or online |
| RL truly needed | a rule or MPC does it | the world changes or fights back, and many decisions repeat |
| MVP in 8 weeks | needs a lab, a fleet, a building | a laptop and a hobby board |
| your three circles | uses one | uses RL, embedded and security |
| low liability | a failure can hurt people or stop a plant | a failure only costs you |

| # | Pull ×2 | Access ×2 | RL | MVP | Circles | Liability | **Total** |
|---|---|---|---|---|---|---|---|
| **2 + 11 + 1, combined (section 4)** | 4 | 2 | 1 | 2 | 2 | 2 | **13** |
| 4 CRA kit | 4 | 2 | 0 | 2 | 1 | 2 | **11** |
| 1 alert triage | 4 | 0 | 1 | 1 | 2 | 2 | **10** |
| 12 anti-jamming bandit | 0 | 2 | 2 | 2 | 2 | 2 | **10** |
| 2 shield, blocking mode | 4 | 2 | 0 | 2 | 1 | 0 | **9** |
| 6 solar scheduler | 0 | 2 | 2 | 2 | 1 | 2 | **9** |
| 3 cyber range | 0 | 2 | 1 | 1 | 2 | 2 | **8** |
| 11 black box, alone | 2 | 0 | 0 | 1 | 2 | 1 | **6** |
| 5 HVAC retrofit | 2 | 0 | 1 | 0 | 1 | 1 | **5** |
| 7 demand response | 2 | 0 | 0 | 1 | 1 | 1 | **5** |
| 8 EV charging | 2 | 0 | 0 | 1 | 0 | 2 | **5** |
| 9 drone landing | 0 | 0 | 2 | 1 | 1 | 0 | **4** |
| 10 robot fleet | 2 | 0 | 2 | 0 | 0 | 0 | **4** |

**Read the RL column.** RL is truly needed in #6, #9, #10 and #12, but only #12 also scores well on the rest. The two strongest **businesses** need little or no RL. That is the main lesson of this page.

## 3. The council verdict

**Where the council agrees**

- The buyer pull comes from attacks and laws (FrostyGoop, NIS2, CRA, Machinery Regulation). All of them push towards shields, logs and compliance, not towards learning controllers.
- RL is truly needed only where the world changes or fights back and nobody has a model: #6, #12, and #1 as a bandit.
- Drop #5, #7, #8, #9, #10: no access for a student, strong non-RL baselines (MPC, MILP), or a lab and certification you cannot pay for.
- Talk to buyers before you write product code.

**Where the council clashes**

| Question | One side | Other side |
|---|---|---|
| the Modbus shield (#2) | strongest pull, buildable on a Raspberry Pi in 8 weeks | a box that blocks writes can stop a plant: liability. Sales take months |
| the CRA kit (#4) | the clearest buyer, deadline and pain | no RL, crowded with compliance software: a different company |
| alert triage (#1) | an honest bandit, fed by the engineer's clicks | plant alerts are confidential: no data, no tap for a student |
| black box for robots (#11) | a hard deadline (20 Jan 2027) and few tools | robot makers may wait for standards: the market has not formed |

**Blind spots found in the peer review** (all five reviewers chose the same strongest answer: "choose the buyer before the algorithm")

- **Liability.** Start in monitor-only mode. Blocking comes later, chosen by the customer, and the box must let traffic through if it fails.
- **Competitors.** Large companies already sell industrial monitoring (Claroty, Nozomi, Dragos), and industrial firewalls exist. Aim at the sites they serve badly: small, cheap, simple.
- **Channel.** Operators trust their integrators. Sell with an integrator, not alone.
- **Team.** The missing co-founder probably knows industrial sites and sales.
- **Money.** University incubators, student grants, and a thesis on the same subject can carry the first year.
- **Course value.** The chosen path must still teach RL: bandits, poisoning, shields, logged-data evaluation.

## 4. The recommendation: one product in three layers, plus one RL proof

**Company track: an "OT guard" for small heating and water operators**

| Layer | What it does | RL? | When |
|---|---|---|---|
| 1. monitor | watches every Modbus write (from a mirror port) and flags those outside physical limits: range, rate of change. Never blocks. | no | first |
| 2. evidence log | a tamper-evident log of every flag and every operator decision, for incident reports (NIS2) and audits | no | second |
| 3. learned ranking | a contextual bandit re-ranks the flags from the engineer's accept/reject clicks | **yes**, small and honest | third, once real flags exist |
| later: block | blocking mode, switched on by the customer, fail-open | no | only after pilots |

What this path teaches, in course chapters:

| Concept | Where it appears in the product | Chapter |
|---|---|---|
| contextual bandit, feedback as reward | layer 3 | [01](../1-foundations/01-bandits.md), [21](../5-security-and-projects/21-rl-for-cybersecurity.md) §2 |
| a world that changes: constant step size | operators and attackers change habits | [01](../1-foundations/01-bandits.md) §3 |
| poisoning | an attacker who can click "reject" trains the ranker to hide attacks | [21](../5-security-and-projects/21-rl-for-cybersecurity.md) §4 |
| shield | the limit table is a shield on the plant | [19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md) |
| logged-data evaluation | test the ranker on recorded flags before any live use | [18](../4-embedded-iot-robotics/18-rl-for-iot.md) §6 |
| evaluation with a baseline | ranker vs "loudest source first" | [07](../1-foundations/07-evaluation.md), [21](../5-security-and-projects/21-rl-for-cybersecurity.md) §2 |

**Portfolio track: #12, the anti-jamming bandit on a microcontroller** (project E of [22](../5-security-and-projects/22-from-course-to-projects.md) §7). It is a real RL fit, measurable, publishable, and it proves the three circles to employers, investors and co-founders.

**Side option: #4, the CRA kit,** only if you need income. Treat it as a separate small business or as consulting.

## 5. Lean Canvas of the OT guard

Prices reuse the illustrative example of [24](24-from-idea-to-startup.md) §7.

| # | Box | First answer, to be tested |
|---|---|---|
| 1 | customers | small district-heating and water operators without a security team. Early adopters: those who had an incident, or an audit due under NIS2 |
| 2 | problem | (a) nobody sees a dangerous write until something breaks. (b) incident reports need evidence they do not keep. (c) big monitoring products are too expensive and complex for them. Today: nothing, or a yearly consultant |
| 3 | value proposition | "See every dangerous command to your controllers, with proof, in one afternoon of installation" |
| 4 | solution | monitor-only guard, evidence log, ranked flags |
| 5 | channels | OT integrators who already maintain these sites; sector events |
| 6 | revenue | box + monthly subscription (example: 300 € + 40 €/month) |
| 7 | costs | BOM, your time, travel for pilots, later certification work (IEC 62443) |
| 8 | key metrics | letters of intent, pilots, pilot → paid conversion, real dangerous writes found per site per month |
| 9 | unfair advantage | none yet. Candidates: labelled feedback data from every pilot (the ranker improves per site), integrator partnerships, a founder fluent in both control loops and protocols |

## 6. The first 12 weeks, after the report

**The one thing first: 10 conversations before any product code.** Five with OT integrators, five with small operators.

Ask about the past, not about your idea ([24](24-from-idea-to-startup.md) §11):

1. Tell me about the last time a controller received a command it should not have.
2. How did you find out, and how long did it take?
3. What do you log today, and who reads it?
4. What did the last incident cost you: hours, money, a fine?
5. Who decides to buy a security tool, and what was the last one you bought?

| Weeks | Do (you write all the code) | Finished when |
|---|---|---|
| 1-2 | the 10 conversations | **continue** if at least 3 of 10 describe a recent painful case or an audit need about writes to controllers |
| 3-4 | a simulated heating plant (Modbus server) and a replay of out-of-range writes, inspired by FrostyGoop | the replay runs with one command |
| 5-6 | layer 1 on a Raspberry Pi, monitor only | every replayed bad write is flagged; false flags on normal traffic are counted |
| 7-8 | layer 2, tamper-evident log, and a 2-minute demo video | editing one log line is detected |
| 9-10 | layer 3 offline: bandit ranker vs "loudest first", on simulated flags and simulated feedback | a comparison over several seeds, with intervals ([07](../1-foundations/07-evaluation.md)) |
| 11-12 | show the demo to the 10 contacts; ask for a pilot or a letter of intent | at least 1 pilot or letter |

**Stop rule, written now:** if there is no pilot and no letter of intent by week 12, pivot. Try integrators as the buyers, or make #12 your main track.

## 7. Check yourself

1. Why do the two strongest businesses in section 2 need little or no RL?
2. Why must the guard start in monitor-only mode?
3. Where does RL enter the OT guard, and what is its reward?
4. How could an attacker poison layer 3?
5. Why keep #12 as a portfolio track?

<details><summary>Answers</summary>

1. Their buyer pull comes from attacks and laws, which ask for shields, logs and reports. Rules solve those jobs.
2. A blocking box that fails or errs can stop a plant: the liability is too high for a new founder.
3. In layer 3: a contextual bandit re-ranks the flags. Its reward is the engineer's "accept" click on a flag.
4. By generating many false flags that the engineer rejects, or by controlling the clicks, so the ranker learns to push real attacks down.
5. It is a real RL fit that you can measure and publish, and it proves RL, embedded and security together.

</details>

**Back:** [Part 6](README.md) · [24 — Method](24-from-idea-to-startup.md)
