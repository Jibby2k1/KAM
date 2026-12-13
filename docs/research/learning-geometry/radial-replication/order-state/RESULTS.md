# Trained weights dampened order sensitivity more than Adam history did

![Head sensitivity by initial weights and optimizer history](factorial.png)

Shuffle the same 128 batches two ways, then show both runs the same next 384 batches. Before the shuffle, independently choose whether the network and Adam inherit 512 updates. This gives four starting states. Two are deliberately artificial. In one, Adam carries a history from a network whose weights we discarded.

Restrict one second-layer head at a time to three positions. Measure the increase in calibrated loss, subtract the mean across the three heads, and sort them within each report to remove simple relabeling. The graph shows the root mean square difference between the two shuffles in millinats per token. Lower means the two orders produced more similar patterns.

## What moved?

With fresh Adam, inheriting weights reduced sensitivity from 17.53 to 2.19 for dot and 16.70 to 2.24 for radial. Inheriting Adam alone left sensitivity at 9.59 and 9.67. Inheriting both gave 1.76 and 1.86.

For inference we compare squared differences. Average the reduction from prior weights over both optimizer states, and the reduction from prior Adam over both weight states. Subtracting these two averages cancels the fully fresh and fully trained cells. The direct comparison therefore asks which of the two hybrid states showed less sensitivity.

| Reduction in squared millinats | Dot | Radial |
|---|---:|---:|
| Prior weights | 195.7 [97.1, 370.4] | 182.0 [103.7, 306.7] |
| Prior Adam | 108.6 [16.1, 293.9] | 93.5 [−28.1, 252.6] |
| Weights minus Adam | 87.1 [22.3, 206.5] | 88.5 [21.3, 204.5] |

The weights helped under both optimizer states. With trained weights, retaining Adam also reduced sensitivity for both models. The average Adam effect and the interaction remained uncertain for radial. Retaining physical head identities preserved these decisions. Order sensitivity of ordinary report loss fell with both components. This experiment does not measure whether the average prediction improved or whether the same circuits formed.

## Evidence

These are 12 paired starts on 1,024 previously studied PNNL reports. We used 50,000 crossed bootstrap draws over starts and reports with adjustment across 54 contrasts. The question followed earlier results. Related reports, few starts, and artificial combinations of weights and optimizer memory limit generalization. Adam history includes the step counter. The original archive lacked optimizer hashes, so we checked reconstructed state across shuffles and replayed the first 128 native updates exactly.

[All contrasts](tests.csv) · [Decisions](decision.log) · [Independent checks](independent.log)
