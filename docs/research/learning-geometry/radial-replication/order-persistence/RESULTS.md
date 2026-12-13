# The effect of a later shuffle fades faster

![Differences in ordinary loss and in head roles after 384 common training updates](persistence.png)

Start with two orderings of the same 128 batches. Give the pair to freshly initialized models or to models that have already trained on 512 batches. Follow both pairs with the same 384 batches. The lines show how sensitive the models are to the order of the 128 batches. A change in sensitivity does not tell us which ordering predicts better.

The earlier shuffle left about the same difference in ordinary loss after the follow-up. The later shuffle’s effect shrank sharply. When we instead measured each head’s contribution by blocking older context, the earlier difference grew while the later one shrank. We allowed the best matching of the three heads separately for every report.

## Testing the change directly

For each start and report, square the difference between the two orders. For each age, subtract the immediate squared difference from the squared difference after the follow-up. Finally subtract the change in the later group from the change in the earlier group. Positive means the earlier effect grew more or faded less.

| Difference of changes, squared millinats per token | Dot | Radial |
|---|---:|---:|
| Ordinary loss, calibrated | 1,897 [1,358, 2,312] | 1,829 [1,440, 2,241] |
| Ordinary loss, raw | 2,283 [1,747, 2,801] | 2,244 [1,804, 2,782] |
| Relative head roles | 337 [203, 610] | 310 [175, 548] |

The calibrated effect appeared primarily in variation across reports. The squared change in the overall mean did not resolve for either scorer. The early group’s calibrated loss sensitivity changed by −4 [−520, 368] for dot and −20 [−424, 396] for radial. This leaves a range of plausible changes. The corresponding later changes were −1,901 [−2,129, −1,698] and −1,849 [−2,051, −1,668].

The measured head pattern and ordinary prediction sensitivity follow different paths. These comparisons do not establish that head changes caused the prediction differences. Warmup changes both the parameters and optimizer state.

This exploratory test used the same 12 starts and 1,024 opened PNNL reports. All 18 contrasts share 50,000 paired bootstrap draws over starts and reports, with Bonferroni adjustment. Intervals do not correct for selecting this question after seeing the original results.

[All estimates in squared nats](effects.csv)

An independent audit ([estimates](verified.csv)) verified 96 receipts, all 18 estimates, 36 interval endpoints and 18 sign counts. The largest discrepancy was below 9 × 10⁻¹⁹.
