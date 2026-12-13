# Learning a rule can make the network depend on it

Does a model predict better if it can learn how strongly to penalize long keys? We trained small decoders from two starting points and evaluated 256 new books and 256 new research abstracts. Every paired fit favored learning the penalty over learning attention temperature. **The penalty failed to improve over the fixed rule.** Temperature was a weak comparator in this experiment.

![Paired loss comparisons and decomposition after resetting the learned penalty](effects.png)

Positive savings favor the learned penalty. The left plot compares separate training procedures. The right plot splits its advantage over the same fixed rule into two terms that add exactly. Bars show approximate simultaneous intervals.

## The test

Each head scores a visible key k against a query q using

    score = exp(τ) × (q · k − λ ‖k‖² / 2) / √64.

The dot start sets λ to zero. The radial start sets it to one. A head can change the order of the keys by changing λ. Multiplying all scores by a positive number preserves that order at fixed representations. The four training procedures use the same initial backbone, batches and native scores within each starting rule.

| Arm | What changes during training |
|---|---|
| F | Only the backbone and the common probe. The scoring rule stays fixed. |
| P | Each of six heads learns an inward coordinate u between 0 and 1. For a dot start λ = u. For a radial start λ = 1 − u. |
| T | Each head learns a log inverse temperature τ between −1 and 1. |
| S | One inward coordinate per layer, shared by three heads. |

The 16 paired training blocks used independent starting seeds and batch orders, eight fits each. All 128 models trained for 512 AdamW updates on 4,096 windows of 150 next-token targets, batch size 32. Four passes mean 2,457,600 exposures per model and 614,400 distinct training positions. The windows came from ACL, Reuters and BillSum. A two-layer width-192 decoder with a 2,046-token vocabulary uses three local positions per attention operation. Common learned self corrections stay active. Each endpoint's disabled controls exactly reproduced the first 128 ordinary updates in the trajectory checks.

## Fresh work results

| Panel and start | Fixed PPL | Head penalty PPL | Temperature PPL | Layer penalty PPL | Penalty saving vs fixed |
|---|---:|---:|---:|---:|---:|
| Books · dot | 745.68 | 747.12 | 755.37 | 747.44 | −1.94 [−5.04, 0.65] |
| Books · radial | 751.04 | 751.07 | 759.54 | 751.07 | −0.04 [−0.27, 0.18] |
| Abstracts · dot | 187.81 | 188.05 | 190.00 | 188.12 | −1.27 [−4.25, 1.09] |
| Abstracts · radial | 188.57 | 188.57 | 190.54 | 188.57 | −0.01 [−0.24, 0.32] |

Perplexity is the exponential of pooled mean log loss. Savings are millinats per target. The head penalty saved 10.30–11.22 against learned temperature, which itself lost ground against fixed attention in every comparison. The primary test required a saving above 1 millinat against temperature and **both** fixed rules on both sources from both starts. It failed. No broad benefit from learning separate settings per head was established.

## A worked intervention

At the dot start on abstracts, reset only the six learned penalties to zero. This costs 6.42 millinats per target. It is tempting to call that the gain from learning a penalty. But the reset backbone trails a network trained with fixed dot attention by 7.70. The exact decomposition using unrounded values is

    total saving = fixed loss − reset loss + reset loss − learned loss
                 ≈ −7.70 + 6.42 ≈ −1.27 millinats per target.

The network learned to use those settings. Training without them from the beginning was still competitive. Transplanting the settings onto the fixed backbone helped less than using them in their own backbone, with the interaction positive in all four comparisons. That observation alone cannot meet the registered co-adaptation criterion, which also requires the primary win. The order of intervention matters. [All 48 contrasts](tests.csv) include resets, transplants, within-layer pooling and cyclic rotations.

## What moved?

![Six attention heads from two initial rules through 512 training updates](rule-trajectories.png)

The mean inward coordinate at update 512 was 0.344 from dot and 0.016 from radial. This corresponds to final λ values near 0.344 and 0.984. The mean direct attention movement was 5.53% and 0.23% respectively. These are descriptive means on the same training probe, comparing effective attention with a reset at the same query and key vectors. Head numbers need not identify corresponding functions across fits.

For each head, let v be the derivative of its score vector with respect to λ and w the derivative with respect to τ. Measure an inner product by averaging within-query covariance under raw attention. The part of the penalty direction that one temperature cannot reproduce has squared length

    D = ⟨v,v⟩ − ⟨v,w⟩² / ⟨w,w⟩.

For a zero temperature direction use the full squared length of v. This geometry measures local sensitivity before self correction. Predictive benefit also depends on how that direction lines up with the loss gradient. The plot shows the square root of mean D.

Initial learning rates for the extra coordinates divide the backbone rate by their training-probe direction norm floored at 0.1. Shared coordinates use a root mean square over heads. Scalar projections preserve Adam moments. They have no weight decay or gradient clipping. The backbone gradient norm is clipped at one. This matches initial sensitivity approximately. Temperature can move both ways and the penalty starts at a boundary.

## Uncertainty and scope

Each source contributes 38,400 targets per fit at the final checkpoint. The work identities were held out, but the genres and all book surnames appeared in prior material. Six abstracts shared short token sequences with earlier evaluation texts. Excluding them left the penalty advantage over temperature near 10.3 millinats from both starts. No 16-token match with training or calibration was found. Do not infer transfer to new authors, publishers or unrelated genres.

The analysis paired 100,000 resamples of 16 training blocks with surname or journal resamples. Intervals adjust for 48 tests. Only six journals contribute, so the extreme tails are uncertain. The decision required both bounds above the relevant floor, at least 13 positive fits and a positive estimate after deleting any single source group. A separate implementation verified every interval, 768 fit margins, 6,288 deletion cases and the final decisions. All 5,632 copy and restore pairs matched exactly.

[Perplexity, rank and accuracy](scores.csv) · [Selected large subgroups and equal-journal weighting](sensitivity.csv) · [Journal-month sensitivity](month_sensitivity.csv) · [Checkpoint means](trajectories.csv)

Rebuild the plots from these aggregates with Python, NumPy and Matplotlib using `python effects.py` and `python plot.py trajectories.csv rule-trajectories.png`. The aggregate release omits individual works and cannot reproduce the paired resampling independently.
