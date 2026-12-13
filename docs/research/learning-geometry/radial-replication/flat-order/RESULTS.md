# Early batch order still matters with a constant first-pass learning rate

![Shuffling the first 128 batches changes head roles more often than shuffling the following 896](order.png)

Each experiment crosses two permutations of the first 128 batches with two permutations of the next 896, followed by an identical second pass. Each batch retains its examples. We subtract the average across the three heads in layer two so a change shared by every head disappears. We then compare the mean squared movement after shuffling each part of the first pass.

| Measurement | Dot, positive bundles | Radial, positive bundles |
|---|---:|---:|
| Attention beyond the last three positions | 11/12 | 12/12 |
| Change in loss when blocking older context | 10/12 | 12/12 |

All four adjusted intervals excluded zero in favor of the early batches. All four means stayed positive after dropping any one bundle, although one bundle accounted for up to 82% of a gap. The direction at update 128 did not reliably predict the final loss response for dot. The shared secondary test failed.

On 1,024 previously examined PNNL reports, clean final NLL averaged 4.88994 for dot and 4.87783 for radial, compared with 4.90858 and 4.89740 under the original schedule. These are descriptive figures. The design tested sensitivity to order. It establishes neither a preferred ordering nor an architecture advantage.

A constant first pass preserves the summed rate while changing its peak, timing and squared sum. The original schedule was unnecessary for this pattern. The study cannot isolate warmup or explain the mechanism.

All 48 jobs completed in 4,835 summed L4 seconds. The replay covered 96 final models and 672 checkpoints. An independent check reproduced all 48 estimates and 96 interval endpoints across the two analyses. See [definitions and inference](STATS.md), [within-schedule results](tests.csv), [paired differences](paired.csv), [sensitivity](audit.log) and [independent check](paired-audit.log).
