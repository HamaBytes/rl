# 22 — From the course to your own projects

> **Question:** how do you find a project that is yours, choose it well, and finish it?
> **You need:** nothing for sections 1 to 5. The projects of sections 6 and 7 name their chapters.
> **Use now:** section 5 (work method). **Use after the report:** the rest.
> Sections 1 to 5 are a method proposed by this course, not a measured result, except where a source is given.

## 1. What other engineers can check

A grade says that you followed a course. A project says what you can do, if another person can check it.

| Level | Evidence | Who can check it |
|---|---|---|
| 1 | "I followed a tutorial" | nobody |
| 2 | code that runs on your computer | you |
| 3 | code that runs with one command on another computer | anybody |
| 4 | a comparison with a baseline, several seeds, and the failures | an engineer |
| 5 | a real device, with measured time, energy or errors | an engineer in the field |
| 6 | a question that nobody had answered, with your answer | a researcher |

Your MountainCar report reaches level 4 if you keep the 10 seeds and the CSV rule. Many public MountainCar repositories stop at level 2 or 3: see [09e](../2-mountaincar-paper/09e-related-implementations.md), section 2, where almost none report several training seeds.

## 2. Find ideas: the same mathematics in three fields

Engineers who know one field see one problem. If you know the structure, you can carry a solution from one field to another.

| Structure | IoT | Robotics | Cybersecurity |
|---|---|---|---|
| hidden state ([02](../1-foundations/02-states-markov-mdp.md)) | weather | load, friction | intention of the visitor |
| world that changes ([01](../1-foundations/01-bandits.md), constant step) | channel gets busy | parts wear out | attacker changes method |
| price of exploring | lost message | fall, broken part | honest user blocked |
| shield ([19](../4-embedded-iot-robotics/19-safe-rl-on-hardware.md)) | minimum battery | braking distance | list of allowed actions |
| delay ([16](../4-embedded-iot-robotics/16-control-and-rl.md)) | sleep time | actuator lag | alert queue |
| cheap hand rule | threshold on the battery | PD controller | block after 5 failures |

**Method 1: transfer.** Take a solution in one column and ask for its twin in another column.

*Example.* Robotics has the shield: a simple program refuses dangerous commands. Twin in cybersecurity: an agent that proposes to isolate devices, and a rule that refuses to isolate the last working gateway.

**Method 2: the grid.** An idea = a **repeated decision** × something **hidden or changing** × a **constraint**.

| Repeated decision | Hidden or changing | Constraint |
|---|---|---|
| when to measure | battery, weather | 10 KB of RAM |
| which channel, which route | interference, jammer | no network for a day |
| which speed, which gain | load, floor, wear | never touch the end stops |
| which alert, which device | attacker | one human, 50 alerts per day |

*Example.* "Which channel" × "a jammer that learns" × "10 KB of RAM" gives: *which unpredictable strategy fits on a microcontroller, and how many messages does it save?* This is project E below.

**Method 3: the broken assumption.** Take one sentence of a paper and ask "and if it is false?". The paper of your project assumes that a 12 × 12 grid is enough. Your hypothesis H1 tests it.

**Exercise.** Write 10 ideas with method 2 in one session. Do not judge them. Section 3 does that.

## 3. Choose: five questions

Give 0, 1 or 2 points to each question.

| # | Question | 0 | 2 |
|---|---|---|---|
| 1 | Can I measure success with one number? | no | yes, automatically |
| 2 | Is there a baseline without RL? | none | one that I can write in a day |
| 3 | Can I see a first result quickly, in simulation? | needs hardware first | numpy is enough |
| 4 | Do I have the parts, the data and the right to test? | no | yes, today |
| 5 | Do I learn something that I cannot do now? | no | yes, one clear thing |

**Decision.** A 0 at question 1 or 4 stops the idea. Otherwise take the highest total.

**Example.** Alert triage on invented data: 2 + 2 + 2 + 2 + 1 = **9**. Walking robot: 1 + 1 + 1 + 0 + 2: **stopped** by question 4.

**Stop rule, written before you start.** "I stop or change the question if [number] after [date]." It protects you from a project that never ends.

## 4. The one-page project sheet

Fill it before any code. If you cannot fill a line, the project is not ready.

| Line | Example: project 7, alert triage |
|---|---|
| question, one sentence | does a bandit find more real alerts than "inspect the loudest source", with 50 inspections per day? |
| state, action, reward | none · source to inspect · 1 if the alert was real |
| what is hidden or changes | the attacker moves to another source |
| baseline | loudest source; random |
| metric | real alerts found per 100 inspections, 20 seeds |
| smallest version | 5 sources, invented rates, numpy |
| hypothesis and rejection rule | the bandit beats the loudest source by at least 5 per 100; rejected if the interval contains 0 |
| stop rule | stop if the baseline is still better after the constant-step version |
| what I learn | bandits under change |

## 5. Work method

**One block of one hour.**

| Minutes | Do | Why |
|---|---|---|
| 0 to 10 | on a blank page, without notes: write yesterday's formula or idea, then check | testing yourself is one of the two techniques rated highest by Dunlosky et al. (2013) |
| 10 to 50 | build **one** thing that has a check | a check tells you when to stop |
| 50 to 60 | write the log | tomorrow starts without searching |

The second technique rated highest in that review is *distributed practice*: several short sessions on different days instead of one long one. Rereading and highlighting are rated low.

**The log: four lines per day.**

```
date | what I expected | what I measured | what I do next
```

The second column is the important one. Write your prediction **before** you run. A wrong prediction shows you exactly what you do not understand yet.

**Order inside a project.** Never change this order:

1. Baseline, with its number.
2. Smallest version that runs from start to end, even if it is bad.
3. Automatic measure, saved in a CSV.
4. Change one thing. Measure again.
5. Write the result, including "no improvement".

**When you are blocked for 30 minutes.** Write the smallest case that fails, with the expected and the real value. Often you find the error while you write. If not, you now have a good question for a teacher, a forum or Claude.

**When you use an AI assistant.** Ask for a review, a counter-example or a test, and write the code yourself. Rule: do not keep a line that you cannot explain aloud. The oral will test this.

**Once per week, 20 minutes.** Which number improved? Which prediction was wrong? What do I stop doing? What is the single result of next week?

## 6. Nine small projects

Each one is possible in simulation first. None needs a neural network. All the attacks stay inside your own simulator.

| # | Field | Decision | Hidden or changing | Baseline without RL | Metric | Chapters |
|---|---|---|---|---|---|---|
| 1 | IoT | radio data rate | distance, interference | one middle rate | energy per delivered message | 01, 18 |
| 2 | IoT | sleep time of a sensor | rare events | fixed period | missed events per joule | 06, 18 |
| 3 | IoT | water a plant or not | soil, weather | humidity threshold | litres used, dry hours | 06, 18 |
| 4 | robotics | speed of a line follower | battery, floor | one fixed speed | lap time, exits from the line | 06, 19 |
| 5 | robotics | one of 5 gain sets for a motor | load | the middle set | tracking error | 01, 16 |
| 6 | robotics | when to return to the charger | consumption | threshold at 20% | empty batteries, work done | 03b, 06 |
| 7 | cybersecurity | which alert source to inspect | attacker moves | the loudest source | real alerts per 100 inspections | 01, 21 |
| 8 | cybersecurity | delay after a failed login | honest user or attacker | block after 5 failures | attacks passed, honest users blocked | 06, 21 |
| 9 | cybersecurity | which imitated service a honeypot shows, in your lab | interest of the visitor | one fixed service | recorded interactions | 01, 21 |

**The rule of [20](../4-embedded-iot-robotics/20-build-projects.md) applies:** if RL does not beat the baseline, write that. It is a valid result.

## 7. Project E: a secure node that adapts

One project that joins your three fields. Projects A to D are in [20](../4-embedded-iot-robotics/20-build-projects.md).

**Question.** On a microcontroller, which channel strategy delivers the most messages per joule when the channels change, or when a simulated adversary reacts?

**Parts:** two ESP32 boards, one current sensor (INA219 or similar), your ThingsBoard server. **Theory:** [01](../1-foundations/01-bandits.md), [17](../4-embedded-iot-robotics/17-policy-on-microcontroller.md), [18](../4-embedded-iot-robotics/18-rl-for-iot.md), [21](21-rl-for-cybersecurity.md).

```mermaid
flowchart LR
    S["Sender board<br/>strategy"] -->|"message"| R["Receiver board<br/>drops messages<br/>= simulated jammer"]
    R -->|"authenticated<br/>acknowledgement"| S
    S -->|"signed counts"| T["Server<br/>compares the counts"]
    R -->|"signed counts"| T
```

**Never transmit a jamming signal.** The receiver simulates the jammer: it ignores the messages of the blocked channel.

| Stage | Finished when |
|---|---|
| E1 simulation | the table of [21](21-rl-for-cybersecurity.md), section 3, within 1 point |
| E2 same decisions on the chip | same random numbers on PC and chip → 100% identical channels |
| E3 real delivery rates | each channel measured on your bench, 1,000 messages each |
| E4 authenticated acknowledgements | 1,000 forged or replayed messages: 0 accepted |
| E5 energy | joules per delivered message for fixed, random, ε-greedy and Exp3 |
| E6 hidden acknowledgements | the server detects a hidden share of 25%, and you state after how many messages |
| E7 signed strategy update | a modified file is refused; return to the old version tested |

**Before you call it new,** search for it: 1 hour on arXiv and GitHub, with the 5 closest works in a table. This search has not been done yet.

## 8. Show the result

1. First line of the README: the question. Second line: the answer, with its number.
2. One figure: your method against the baseline, with the spread.
3. One command that reproduces the figure.
4. One paragraph: what failed.

**One minute aloud:** "I asked [question]. The simple solution gives [number]. Mine gives [number], over [n] seeds. It fails when [case]." Practise it with your MountainCar result: this is also the opening of your oral.

## 9. Exercises

1. Use method 1: what is the twin of "minimum battery" in cybersecurity?
2. Score project 4 for yourself with section 3.
3. Fill the sheet of section 4 for one idea of your own.
4. Why must the prediction be written before the run?

<details><summary>Answers</summary>

1. One possible answer: a minimum number of inspections kept free every day for a new, unknown source.
2. It depends on your parts. Without a robot, question 4 gives 0 and the project waits.
3. Check: the metric is one number, and the rejection rule can really happen.
4. After the run, every result looks expected. Only a written prediction can be wrong, and a wrong prediction teaches you something.
</details>

**Sources:** [Dunlosky et al., 2013, *Improving Students' Learning With Effective Learning Techniques*](https://www.psychologicalscience.org/journals/pspi/1529100612453266/) (checked through summaries, not read in full)

**Next:** [Part 6 — crossover and startups](../6-crossover-and-startups/README.md), to turn a project into a company. · **Back:** [course map](../README.md) · [roadmap](../ROADMAP.md)
