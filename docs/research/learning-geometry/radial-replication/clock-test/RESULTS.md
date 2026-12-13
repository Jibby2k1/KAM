# A large first step did not establish a lasting effect of the counter

![Effects of the clock and saved averages on head sensitivity](factorial.png)

We held trained parameters fixed, then independently restored Adam’s two gradient averages and its step counter. Each model saw the same 128 batches in two orders followed by 384 identical updates. At the first update after the switch, resetting the counter made the adaptive part of the update 2.244–2.308 times as long. This agrees with the matched-moment bounds. The actual training paths can diverge thereafter.

## Which changes lasted through the follow-up?

Each point measures how differently the two orders affected the three heads’ use of older context on 1,024 previously examined PNNL reports. For each head restrict its access to three positions, measure added loss, subtract the mean across heads, and sort within each report before comparing. Lower means more similar patterns. Saved averages reduced the squared discrepancy at both counter settings in both scorers. Their average effect was positive at all 12 starts for each scorer.

The figure shows root mean squares. The table gives reductions in mean squares, measured in squared millinats per token. Each main effect averages over both settings of the other variable. The final row directly compares their contributions.

| Reduction | Dot | Radial |
|---|---:|---:|
| Keep gradient averages | 1.703 [1.219, 2.361] | 1.537 [0.688, 2.534] |
| Keep step counter | −0.014 [−0.800, 0.438] | 0.030 [−0.310, 0.315] |
| Averages minus counter | 1.717 [0.879, 3.035] | 1.507 [0.589, 2.465] |

The counter alone remains unresolved. The same primary conclusions held when preserving head indices. For the secondary loss-sensitivity measure the interaction cleared the interval, so the counter may matter differently with different histories. The test does not establish a change in average accuracy, permanence, or superiority of a scoring rule.

We used 50,000 paired bootstrap draws over starts and reports and adjusted 54 contrasts. The reports were previously opened and may be related. Both native controls were reused from verified earlier experiments. Twelve new jobs used 1,194 L4 seconds.

[All contrasts](tests.csv) · [Decisions](decision.log) · [First step and independent audit](independent.log)
