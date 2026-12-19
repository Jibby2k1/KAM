# Does matching the first update erase the spline’s early lead?

**No. Matching every prediction after one update left 97% of the lead at update 32.** Keeping a higher learning rate for one part of ReLU helped more. ReLU recovered 44.81% of addresses at update 32, up from 18.68%. The spline reached 86.52%. By update 128, all three recovered at least 99.89%.

![Matching the first function leaves much of the early gap. After a common optimizer reset, the next effective bend changes differ in size and direction.](steps.svg)

[All 16 readers](summary.csv) · [Paired intervals](contrasts.csv) · [Learning curves](curve.csv) · [Frozen design](PLAN.md)

## The controlled task

Two requests arrive together. The product of two signs tells the first request which of two memory addresses to use. Its partner needs the opposite address. The stored signs vary by source. A shortcut agrees with the right address 87.5% of the time in training and 12.5% in evaluation. The answer itself follows the stored sign with probability 0.8. This is why perfect address recovery can coexist with answer errors.

Each of 24 independent training panels has 96 sources with 16 pairs each, a new noise partition, a random rotation of the eight inputs, and six fresh starts shared across readers. We score all 256 input patterns under the reversed shortcut, including patterns seen during training. The [summary](summary.csv) also gives results on the eight noise vectors missing entirely from each panel. Each reader has 88 scalar slots and trains with ordinary log loss for 128 full-batch Adam updates. The primary checkpoint was fixed at 32.

## Same size, same direction, same function

For one learned projection z the score is

$$a z + \tanh(b)(\lambda |z| + \mu z) = A z + B|z|.$$

The effective slope is A = a + μ tanh(b). The bend coefficient B = λ tanh(b) controls how strongly the slope changes at zero. The spline uses (λ, μ) = (1, 0). ReLU uses (½, ½). Each score combines eight such terms. All readers start at b = 0, with identical predictions.

* **Match bend size.** A multiplier on the first b update matches the length of the eight bend coefficients. Their mean directional cosine with the spline is only 0.144, where 1 means aligned.
* **Match score change size.** A separate multiplier on all parameters matches the root mean square change in the difference between the two query scores on training pairs. The mean cosine is 0.980. This match leaves the ReLU bend change about 45% as large as the spline’s.
* **Match the whole function.** After the spline’s first update, copy its projection matrix and set b = atanh(B/λ) and a = A − μ tanh(b). This matches both slope and bend on every input. We test keeping each reader’s own Adam history and restarting Adam for both readers.
* **Keep the higher rate.** Retain the first bend multiplier, averaging 2.00183, for every b update. This matches the first bend length only. It leaves the coefficient bound and the later directions unconstrained.

The rate matching used only training examples and the paired spline update. The exact first-function intervention uses that update as a reference and is a mechanism test.

| Comparison at update 32 | Spline lead in percentage points | Adjusted interval | Original gap retained |
|---|---:|---:|---:|
| Standard training | 67.84 | [61.10, 73.80] | 100.0% |
| Match first bend size | 65.40 | [58.91, 71.53] | 96.4% |
| Match first score change size | 67.93 | [61.22, 73.87] | 100.1% |
| Match first function exactly | 65.86 | [59.10, 71.66] | 97.1% |
| Exact match and reset Adam for both | 66.27 | [59.73, 72.14] | 97.7% |
| Keep the adjusted bend rate | 41.71 | [35.54, 48.73] | 61.5% |

The ratios are descriptive. Resetting Adam also changes the spline reference. Sustaining the rate improved ReLU by **26.13 points [19.70, 32.47]** over standard training and **23.69 [18.13, 29.43]** over changing only its first update. Both differences were positive in all 24 panels. After the common reset the average benefit of restoring full bend strength was 51.94 points. Removing the coupled linear term added 14.33 points on average. Their interaction was −12.44 [−17.82, −7.28] points, so those average effects depend on the other coefficient. All 36 contrasts are in the [paired table](contrasts.csv). Every update-128 interval was inside the prespecified ±5-point agreement margin.

## Why they separate again

In a post-decision check we examined update two after matching all scores and resetting Adam. At the shared function, call the loss gradients with respect to A and B respectively g and h. The chain rule gives

$$\frac{\partial L}{\partial b}=(1-\tanh^2 b)(\mu g+\lambda h).$$

The same loss gradients in effective coefficients can therefore produce different parameter updates. Measured increments of the projection matrix and free a agreed to within 1.24 × 10⁻¹⁴. The effective bend changes diverged immediately.

| Second update after reset | Bend length relative to spline | Bend direction cosine | Score change cosine |
|---|---:|---:|---:|
| Half bend only | 0.498 | 1.000 | 0.996 |
| Full bend with coupled slope | 1.000 | 0.369 | 0.977 |
| ReLU | 0.499 | 0.148 | 0.978 |

For ReLU, 42.53% of bend updates went in the opposite direction to their spline counterparts. A high cosine between total score changes can hide that difference.

By update 32, 63.19% of the restarted spline’s absolute bend coefficients were at least 0.5, outside ReLU’s reach **if projections are fixed**. Allowing projections to change restores the same function class. For each spline projection z use z′ = z/λ, b′ = b and a′ = λa − μ tanh(b). This represents the same score exactly by positive homogeneity. We checked this conversion on all saved restarted spline checkpoints to within 1.78 × 10⁻¹⁵. This distinguishes training behavior from the existence of a representation. It does not isolate which later updates account for the entire remaining gap.

## Evidence and reproducibility

The prespecified procedure averages paired starts within each panel, then uses 60,000 shared panel bootstrap samples with Bonferroni-adjusted percentile tails over 36 contrasts. A meaningful improvement requires five points, an adjusted lower bound above zero and at least 18 positive panels. The conclusions concern this generated law, initialization and optimizer. They do not establish a general spline advantage or a pretraining gain.

The [independent audit](audit.log) recomputed initial gradients, both first updates, 27,648 saved evaluations and all adjusted comparisons. The maximum first-function mismatch was 4.45 × 10⁻¹⁶ or less. A separate [post-decision replay](replay.log) ran one start in each of six different panels across all 16 arms with stock Adam and uncompressed pairs, using recorded multipliers. It reproduced every recorded address accuracy across 1,152 checkpoints. The [second-update data](second.csv) and [checks](second.log) document the additional mechanism analysis.

To reproduce from a clean directory, use the scripts, PLAN.md, LOCK.sha and CODE.sha with Python 3.12, NumPy 2.3.5 and CPU PyTorch 2.7.1. Run `bash run.sh`, then `python3 second.py`, `python3 replay.py` and `python3 figure.py`. The [figure script](figure.py) uses only the standard library plus curve.csv, contrasts.csv and second.csv.

In the tables S is spline, H is half bend, R is ReLU and M is full bend with the coupled slope. Suffixes n, g, e, x and p denote matching first bend size, matching first score change size, exact matching, exact matching with common reset and persistent rate respectively.
