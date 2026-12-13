# A scalar beats displaced token weights early

We held the network weights fixed at the time of the swap and changed only the history stored by Adam. Each donor trained for 32 updates. Every recipient then continued ordinary training. The original control moved each token weight to the previous window’s counterpart by cyclic displacement. Two simpler controls applied the same multiplier to every token within an update.

| Donor | Dot at 128 | Radial at 128 | Dot at 512 | Radial at 512 |
|---|---:|---:|---:|---:|
| Displaced weights | 38.19 | 37.69 | 7.43 | 7.76 |
| Batch mean | 46.06 | 45.19 | 8.98 | 8.98 |
| One constant | 43.47 | 42.57 | 8.50 | 8.44 |

Entries are calibrated loss savings in millinats per target against ordinary history. Both scalar controls beat displaced weighting on loss and rank at 128. Batch scaling saved an additional 7.87 [5.45, 11.23] for dot and 7.50 [4.78, 10.35] for radial. The constant saved an additional 5.28 [2.95, 8.71] and 4.88 [2.87, 7.57]. The primary equivalence test failed because these benefits could exceed the tolerance. At 512 both scalar controls met the prespecified ±0.005 tolerance for both loss and log rank relative to displaced weights. Both also beat ordinary history.

The scalar averaged about 0.1415 for each scorer. It preserved the direction of the logit gradient at each donor state. The displaced control had an average cosine of about 0.496 with the ordinary logit gradient at its own state. None of the 6,144 donor updates triggered gradient clipping. A large directional change was unnecessary for this early benefit.

**Limitations.** The constant came from a completed training-only pilot for each fit. The two scalar controls required count-derived information to set their scales. The experiment cannot establish that a fixed setting works without the pilot, that scale explains the entire effect, or that the gain survives to 4,096 updates.

We used the same 1,024 opened RFC reports and six starts crossed with four orders as in the earlier transplant study. All 24 jobs completed in 2,244 summed L4 seconds. Independent replay verified 96 historical controls, 384 score arrays and all 144 adjusted interval endpoints. The separate directional checks agree with the decision code at both evaluated checkpoints.

[Setup](PLAN.md) · [Rules](STATS.md) · [All 72 comparisons](tests.csv) · [Scores](scores.csv) · [Audit](independent.log)
