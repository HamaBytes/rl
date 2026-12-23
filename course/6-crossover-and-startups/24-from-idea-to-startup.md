# 24 — From idea to startup: the engineer's method

> **Question:** how do you turn a technical idea into something people pay for, without losing a year?
> **You need:** [22](../5-security-and-projects/22-from-course-to-projects.md) §2-4 (finding and choosing ideas). For the analogy of section 2: [01](../1-foundations/01-bandits.md) and [09k](../2-mountaincar-paper/09k-schedule.md).
> **New words:** job to be done, MVP, leap-of-faith assumption, shadow mode, CAC, LTV, payback, break-even, pivot.
> **Labels:** FACT = with a source. OPINION = this course's judgment. The money example of section 7 uses **invented, illustrative** numbers.

## 1. Why startups die

FACT. CB Insights studied 101 startup post-mortems. The top reason, in **42%** of them, was "no market need": they built something nobody wanted ([Fortune, 2014](https://fortune.com/2014/09/25/why-startups-fail-according-to-their-founders/)).

The method of this page has one goal: find out whether anyone needs the product **before** you spend months building it. It comes from Eric Ries, *The Lean Startup* (2011).

## 2. You already know this method

Finding a startup is a bandit problem ([01](../1-foundations/01-bandits.md)).

| Bandit | Startup search |
|---|---|
| arms | customer segments and ideas |
| one pull | one conversation, one demo, one pilot |
| reward | a strong signal: a letter of intent, a paid pilot, a reorder |
| ε high at the start | talk to many kinds of customers |
| ε decays ([09k](../2-mountaincar-paper/09k-schedule.md)) | focus on the segment that gives the best signals |
| a floor on ε | keep meeting a few new customers every month |
| a world that changes (constant step size) | laws, attacks and prices change: old signals expire |

And your MountainCar hypotheses (H1-H3, with a rejection rule written **before** the runs) are exactly the startup hypotheses of section 4.

## 3. The job to be done

People do not buy a product. They "hire" it to get a job done. Write the job before the product:

> When **[situation]**, I want to **[motivation]**, so I can **[outcome]**.

**Example.** "When a controller receives a strange write at 3 a.m., I want to know within minutes whether it is dangerous, so I can keep the heating running and avoid a fine."

Then ask: what do they use **today**? Often the competitor is not a company. It is Excel, a rule, a consultant once a year, or doing nothing. Your product must be better than that, not better than an ideal.

## 4. Build, measure, learn: plan it backwards

```mermaid
flowchart LR
    I["idea"] -- build --> P["MVP"]
    P -- measure --> D["data"]
    D -- learn --> L["keep or pivot"]
    L --> I
```

**Plan in reverse:**

1. **Learn**: what must I find out? Write the riskiest assumption.
2. **Measure**: which number will tell me, with which threshold?
3. **Build**: what is the smallest thing that produces this number?

**The two leap-of-faith assumptions:**

| Assumption | Question | Example of a test |
|---|---|---|
| value | do they really want it, enough to pay? | 3 of 10 operators sign a letter of intent |
| growth | will new customers keep coming at a sane cost? | one integrator agrees to resell to its clients |

**Write each one like H1:** "If [I do X], then [number] will reach [threshold] by [date], because [reason]. Otherwise I change [what]."

## 5. MVPs for hardware and industry

An **MVP** (minimum viable product) is the cheapest thing that runs one turn of the loop. **One MVP tests one assumption.**

| MVP type | Engineering version | Example |
|---|---|---|
| concierge | you do the job by hand | you read a plant's logs yourself for two weeks and send a report |
| Wizard of Oz | looks automatic, a human works behind | the "AI" ranking is made by you |
| **shadow mode** | the system recommends, a human acts, you compare | Google's cooling AI recommended in 2016 and took control only in 2018 ([23](23-the-new-engineering-world.md) §1) |
| replay on logs | run your agent on recorded data, offline | the logged-data evaluation of [18](../4-embedded-iot-robotics/18-rl-for-iot.md) §6 |
| simulation demo | a 2-minute video on a simulated plant | an attack replayed and blocked |
| landing page or video | test demand before the product exists | a page with "book a pilot" |

**OPINION. Shadow mode is the engineer's best friend.** It is safe for the customer, because nothing is controlled, and it yields a measured comparison. It is also how a learning system earns trust.

## 6. Measure what decides

| Vanity number | Number that decides |
|---|---|
| visits, likes, demo views | letters of intent, paid pilots |
| "people liked it" | hours saved per week, measured against the old way |
| total sign-ups | how many pilots became paying customers |
| lines of code | assumptions tested this month |

**Innovation accounting** works in three steps: measure a **baseline**, try to **tune** the number up one change at a time, then decide to **pivot or persevere**. It is the method of [07](../1-foundations/07-evaluation.md) applied to a company.

## 7. The money, by hand (illustrative numbers)

Take a small box sold to a heating operator: 300 € for the box, then 30 € per month for updates and support.

| Symbol | Meaning | Value |
|---|---|---|
| BOM | bill of materials: what the box costs you | 120 € |
| service cost | your monthly cost per site (cloud, support) | 6 € |
| life | months a customer stays | 36 |
| **CAC** | customer acquisition cost: travel, demos, pilot, per customer won | 400 € |

**Step by step:**

1. Margin on the box: 300 − 120 = **180 €** (60% gross margin).
2. Monthly contribution: 30 − 6 = **24 €** per site.
3. **LTV** (lifetime value) = box margin + monthly contribution × life = 180 + 24 × 36 = 180 + 864 = **1,044 €**.
4. LTV / CAC = 1,044 / 400 = **2.6**. A common rule of thumb asks for at least 3, so this is weak.
5. **Payback**: months to win back the CAC = (400 − 180) / 24 = **9.2 months**.
6. **Break-even**: with 2,000 € of fixed costs per month, you need 2,000 / 24 = 83.3, so **84 sites**.

**What it means.** The price is too low for this CAC. At 40 € per month: contribution 34 €, LTV = 180 + 34 × 36 = **1,404 €**, ratio **3.5**, payback **6.5 months**, break-even **59 sites**. One price change moves everything. Compute these numbers before you set a price, not after.

## 8. The Lean Canvas

One page, filled in this order (Ash Maurya, *Running Lean*, 2012):

| # | Box | Question |
|---|---|---|
| 1 | customer segments | who exactly? who will be first (early adopters)? |
| 2 | problem | top 3 problems, and what they use today |
| 3 | unique value proposition | one sentence: why you, why now |
| 4 | solution | top 3 features, no more |
| 5 | channels | how you reach them: direct, integrators, events |
| 6 | revenue | price, model (box, subscription), LTV |
| 7 | costs | BOM, people, certification, CAC |
| 8 | key metrics | the numbers of section 6 |
| 9 | unfair advantage | what cannot be copied or bought quickly |

A filled example is in [25](25-idea-bank.md) §5.

## 9. Pivot without starting from zero

A **pivot** changes one thing and keeps the rest. The most useful ones for an engineer:

| Pivot | Change | Keep |
|---|---|---|
| zoom-in | one feature becomes the product | the customer |
| customer segment | same product, other buyer (operator → integrator) | the product |
| technology | other algorithm: RL → rules, or rules → RL | the customer and the job |
| channel | direct sales → through integrators | the product |

**Rule.** The customer's job is the anchor. The algorithm is the most replaceable part. You may drop RL and keep the company.

## 10. Industry and hardware: special rules

OPINION, from the advisors' review of [25](25-idea-bank.md) §3.

| Fact of the field | Consequence |
|---|---|
| sales cycles in industrial (OT) security often take 6 to 18 months | start the first conversations before the product is ready |
| a box that blocks commands can stop a plant | start in **monitor-only** mode. If the box fails, traffic must pass (fail-open) unless the customer decides otherwise |
| buyers trust their integrators more than a new founder | sell through, or with, an integrator |
| security standards (IEC 62443) and EU laws (CRA from Dec 2027) apply to what you sell | build logging, secure updates and a vulnerability process from day 1 |
| large companies (Claroty, Nozomi, Dragos and others) sell industrial monitoring | pick a niche they serve badly: small operators, low price, simple install |
| no funding yet | look at university incubators, student grants, and a thesis on the same topic |

## 11. Traps

| Trap | What happens | Defence |
|---|---|---|
| building first | 6 months of code, no buyer | 10 conversations before the first line of product code |
| asking "would you use it?" | everybody says yes | ask about the past: "when did this last happen? what did it cost? what did you do?" |
| RL as the selling point | buyers do not buy algorithms | sell the job done; RL is an internal upgrade |
| vanity metrics | many demo views, no pilot | count letters of intent and pilots |
| no stop rule | the project never ends | "I stop or pivot if [number] after [date]", as in [22](../5-security-and-projects/22-from-course-to-projects.md) §3 |

## 12. Check yourself

1. Write a job statement for a drone maker who fears that wind gusts crash landings.
2. Why is shadow mode a good MVP for a learning controller?
3. LTV = 1,044 € and CAC = 400 €. Is it healthy? What are two ways to fix it?
4. An interviewee says "great idea, I would use it". What do you ask next?
5. Which pivot keeps the customer but drops RL?

<details><summary>Answers</summary>

1. "When a gust hits during landing, I want the drone to stay on its path, so I can stop paying for broken props and lost deliveries."
2. Nothing is controlled, so it is safe. It produces a measured comparison with what the human did, and it builds trust.
3. Ratio 2.6, below the usual 3. Raise the price (at 40 €/month the ratio is 3.5), or lower the CAC, for example through an integrator.
4. Ask about the past: "When did this last happen? What did it cost you? What do you use today?"
5. The technology pivot.

</details>

**Next:** [25 — Idea bank and council verdict](25-idea-bank.md) · **Back:** [Part 6](README.md)
