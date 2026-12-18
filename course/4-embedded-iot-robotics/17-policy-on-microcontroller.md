# 17 — A policy on a microcontroller

> **Question:** how do you put a trained policy on an ESP32 or an STM32, and prove that it is correct and on time?
> **You need:** [0c](../0-prerequisites/0c-maths-for-neural-networks.md), sections 4 and 5 · [08](../2-mountaincar-paper/08-discretization-tile-coding.md).

## 1. Train big, run small

```mermaid
flowchart LR
    T["PC: training<br/>hours, gigabytes"] --> F["freeze the policy"]
    F --> C["convert<br/>table or int8 network"]
    C --> V["verify on the PC<br/>same outputs"]
    V --> M["microcontroller<br/>microseconds, kilobytes"]
    M --> G["verify on the chip<br/>same outputs, time measured"]
```

**Rule 1.** The chip needs the **policy**, not the learning machinery. Critics, target networks and replay buffers stay on the PC.

## 2. Two memories

| Memory | Contains | Property |
|---|---|---|
| Flash | program, constants, policy weights | kept without power; slow to write; wears out |
| RAM | variables, stack, network activations | lost without power; small |

**Rule 2.** Declare the policy as constant, so that it stays in flash and does not use RAM.

## 3. How big is a policy?

| Policy | Calculation | Size |
|---|---|---|
| full 12 × 12 × 3 Q-table, float32 | 432 × 4 | 1,728 bytes |
| only the best action, 1 byte each | 144 × 1 | **144 bytes** |
| only the best action, 2 bits each | 144 × 2 / 8 | **36 bytes** |
| network 3-64-64-1, float32 | 4,481 × 4 | 17,924 bytes = 17.5 KiB |
| same network, int8 weights, int32 biases | 4,352 + 129 × 4 | 4,868 bytes ≈ 4.8 KiB |

**Count a network by hand** (inputs × outputs + biases):

1. 3 → 64: 3 × 64 + 64 = 256
2. 64 → 64: 64 × 64 + 64 = 4,160
3. 64 → 1: 64 + 1 = 65
4. Total: **4,481** parameters

RAM for this network: you keep the outputs of two layers, 2 × 64 floats = **512 bytes**.

**Why 2 bits?** Three actions need the codes 0, 1, 2. Two bits offer 4 codes. One byte then stores 4 actions.

## 4. Integers instead of decimals

### 4.1 The grid index without floating point

Store the position in thousandths: −0.5 becomes −500. Multiply **before** you divide:

```
index = (x − low) × N / range
```

**Example.** x = −500, low = −1200, N = 12, range = 1800: 700 × 12 / 1800 = 8400/1800 = **4** (integer division drops the rest). Same cell as [08](../2-mountaincar-paper/08-discretization-tile-coding.md).

| Trap | Effect |
|---|---|
| divide first | 700/1800 = 0 in integers: always cell 0 |
| product too large for the type | here at most 1800 × 12 = 21,600, below 32,767: fits in int16. With N = 20 it does not |
| no limit at the top edge | reads outside the table: on a chip there is no error message, only a wrong action |

### 4.2 Quantization of a network

**Intuition.** A ruler with 255 marks. You replace each weight by its nearest mark.

```
q = round( w / S )          and back:   w ≈ S × q
S = largest |w| / 127
```

- **S**: scale, the distance between two marks. **q**: integer from −127 to 127.

**Example.** Largest weight 1.2, so S = 1.2/127 = 0.00945. Weight 0.5:

1. 0.5 / 0.00945 = 52.9
2. Round: q = **53**
3. Back: 53 × 0.00945 = **0.5008**. Error 0.0008.

The error is never larger than S/2 = 0.0047.

**Trap.** One giant weight (say 12) makes S ten times larger, and every other weight loses precision. Use one scale per output channel, or limit the weights during training.

**Rule 3.** A small error in the output is not the test. Run the quantized policy **in the closed loop**, and compare the return with the original.

## 5. Time: will it finish before the next period?

**Count multiplications.** The network above needs 3 × 64 + 64 × 64 + 64 = **4,352** multiply-add operations.

**Estimate, not a measurement.** Assume 5 to 10 cycles each in plain C at 100 MHz: 22,000 to 44,000 cycles, or **0.2 to 0.4 ms**. A 10 ms period leaves plenty of room. A 0.1 ms current loop does not.

**Rule 4.** Measure the **worst** case on the chip, not the mean. Toggle a pin at the start and the end, and use an oscilloscope or logic analyser. Or read the cycle counter.

| Helper | What it does |
|---|---|
| FPU | hardware for float32; a Cortex-M4F has one, a Cortex-M0+ has none |
| CMSIS-NN | optimized network functions for Cortex-M; its authors report 4.6 times faster inference |
| LiteRT for Microcontrollers (the former TensorFlow Lite Micro) | runs converted models; Google's documentation says the core fits in 16 KB on a Cortex-M3 |
| RLtools | RL library in pure C++; its authors demonstrate inference, and even training, on microcontrollers |

For a small network, 30 lines of your own C are enough. You will also understand every line.

## 6. Where the policy lives in the firmware

```mermaid
flowchart LR
    T["hardware timer<br/>every 10 ms"] --> S["read sensors"]
    S --> F["filter, scale<br/>exactly as in training"]
    F --> P["policy"]
    P --> L["limits + safety check"]
    L --> M["PWM"]
    L --> W["feed the watchdog"]
    P -.->|"low priority"| R["radio: telemetry"]
```

**Rule 5.** Radio and logging have a lower priority than control. A slow WiFi connection must never delay the motor.

**Rule 6.** The interrupt only signals "time is up". Compute in a high-priority task, not inside the interrupt.

**Rule 7.** The scaling must be **identical** to the training: units, sign, order of inputs, angle zero. Most first failures come from here.

## 7. Prove that the chip computes the same thing

**Golden vectors.**

1. On the PC, draw 200 random observations.
2. Save the observations and the actions of the original policy.
3. Run the C version on the PC with the same inputs. Compare.
4. Run it on the chip, over the serial port. Compare again.

**Reference result.** A trained 3-64-64-1 network exported to C, compared with PyTorch on 200 inputs, for 5 networks: largest difference between 1.8 × 10⁻⁶ and 3.4 × 10⁻⁶. This was on a PC, not on a microcontroller.

| Policy | Accept if |
|---|---|
| table | 100% identical actions |
| float32 network | difference below about 10⁻⁵ |
| int8 network | closed-loop return inside the seed-to-seed spread of the original |

## 8. Learning on the chip itself

One Q-learning update needs one max over 3 values, a few multiplications and additions. Any microcontroller can do it.

**The hard part is memory wear.** Flash accepts a limited number of erase cycles per sector. Many datasheets guarantee about 10,000; check yours.

- Save the table every minute in the same sector: 10,000 minutes ≈ **7 days**, then the guarantee ends.
- Save it every hour: 10,000 hours ≈ **417 days**.
- Every hour, rotating over 10 sectors: more than **11 years**.

**Rule 8.** Learn in RAM and save rarely. Keep two copies with a checksum, so that a power cut during writing is harmless.

## 9. Updating a policy over the air

1. Give each policy a version number and a checksum.
2. **Sign** the file, and verify the signature on the chip. Otherwise anybody on the network can control your motor.
3. Keep the old policy. Return to it if the new one fails its test.
4. Store with the policy: input scaling, period, limits. A policy without them is unusable.

## 10. Build it yourself

| # | Build | Check |
|---|---|---|
| 1 | a table policy as 1 byte per cell, on the PC in C | golden vectors: 100% |
| 2 | the integer index | same cell as the float version on 10,000 random states, except exact edges |
| 3 | packing in 2 bits | unpack and compare all the cells |
| 4 | flash it; send states over serial | golden vectors again |
| 5 | measure the time with a pin | write the worst of 10,000 runs |
| 6 | one small network, float32, then int8 | table of section 7 |

Train the policy on the motor axis of [16](16-control-and-rl.md). It is the plant you will build in [20](20-build-projects.md).

## 11. Check yourself

1. Parameters of a network 4-32-32-2?
2. A 20 × 20 grid with 3 actions at 2 bits per cell: how many bytes?
3. Largest weight 2.54. Scale S? Code of the weight −1?
4. The policy works on the PC and goes crazy on the chip. First three checks?

<details><summary>Answers</summary>

1. 160 + 1,056 + 66 = 1,282.
2. 400 × 2 / 8 = 100 bytes.
3. S = 0.02, q = −50.
4. Golden vectors; input scaling, sign and order; real period and worst time.
</details>

**Sources:** [Jacob et al., 2017, integer quantization](https://arxiv.org/abs/1712.05877) · [CMSIS-NN](https://arxiv.org/abs/1801.06601) · [LiteRT for Microcontrollers](https://developers.google.com/edge/litert/microcontrollers/overview) · [RLtools](https://arxiv.org/abs/2306.03530) (abstracts and search summaries)

**Next:** [18 — RL for IoT](18-rl-for-iot.md)
