# Early batch order changes more than head labels

Suppose two training orders merely exchanged which head does which job. The right relabeling should erase the difference in how the model responds when each head loses access to distant tokens. **Even choosing a different best relabeling for every report leaves a large difference.**

![Sensitivity after matching layer-two heads by several criteria](permutation.png)

The numbers below are the root mean square change in the three centered suppression costs, in millinats per target. Every pair shows the early shuffle followed by the late shuffle. Both received the same 384 follow-up batches. Larger values indicate greater order sensitivity. They do not tell us which order predicts better.

| Matching rule | Dot, early / late | Radial, early / late |
|---|---:|---:|
| Original head labels | 23.54 / 1.78 | 20.11 / 1.95 |
| Development remote attention | 23.91 / 1.78 | 27.51 / 1.95 |
| Best relabeling per pair of fits | 22.62 / 1.78 | 19.61 / 1.95 |
| Best relabeling for each report | 17.53 / 1.76 | 16.70 / 1.86 |

## What the heads attend to and what they contribute

The first match used only mean remote attention on eight development windows, the descriptor retained by the archive. It changed the cold mapping in four of twelve starts for each scorer, and none after warmup. The RMS difference in remote attention after matching was 4.46 versus 0.11 percentage points for dot and 3.52 versus 0.11 for radial. On the loss measurement, development matching actually increased the early discrepancy, particularly for radial. Matching heads by how far they attend is an imperfect way to match their effect on predictions. With held outcomes available, only one cold pair per scorer benefited from changing the global assignment. No warm pair benefited.

For a report, write u and v for the three centered effects measured under the two orders. Minimizing the squared distance between u and a permutation of v amounts to maximizing their inner product, since the two sums of squares are fixed. Sorting both in the same order does this by the rearrangement inequality. The per-report minimum is at most the cost of any single permutation fixed across reports. Both best assignments are retrospective diagnostics.

A difference of two minima does not automatically bound the difference of the original costs. Give the early condition every possible advantage by using its minimum for each report while keeping the late condition at its physical labels. The resulting mean-square gap in squared nats is **0.000304 [0.000151, 0.000619] for dot** and **0.000275 [0.000126, 0.000526] for radial**. This lower-bounds the gap when the late matching does no worse than its physical labels. It is positive in all twelve starts for both scorers. The corresponding immediate loss gaps remain unresolved. All intervals are post hoc paired bootstrap summaries adjusted over twenty comparisons on the opened panel.

## Scope and verification

The test rules out simple head relabeling as a sufficient account of the measured persistent difference. The change could reflect magnitudes, specialization or redistribution across several heads. Shared changes disappear under centering. Model parameters, Adam state, step count and prior data vary together. The result cannot isolate which one creates the sensitivity, establish a new-source effect or show that one architecture performs better.

The development matching stage opened only the saved attention data from each receipt. It saved a checksum before the report analysis. The original physical measurements were recovered from all 96 trajectories. An independent reconstruction used squared differences of head pairs and enumerated all six permutations. All 98,304 per-report minima and all 40 adjusted endpoints agreed, with maximum endpoint discrepancy below 8.3 × 10⁻¹⁸. The global oracle was recalculated inside each of 50,000 bootstrap draws. No new training or GPU work was required.

[Design](PLAN.md) · [Estimates](summary.csv) · [Per-fit mappings](fits.csv) · [Independent verification](independent.log)
