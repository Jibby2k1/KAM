# What does a count table contribute?

[Interactive probability example](https://www.raulv.dev/KAM/results.html#count-transfer) · [Development experiments](../history-path/README.md) · [Scorecard](../../BENCHMARKS.md)

When the neural model is nearly certain the true token is wrong, a second predictor can help even if it performs poorly on its own. This study separates three questions. Does a count mixture transfer to new papers? Does the geometric readout still help once we mix in counts? Can training absorb these gains without a table at prediction time?

## The intervention

Take the IDs absent from the current prefix. Condition the neural model on those IDs, producing p. Form a Witten–Bell distribution from the training transitions following the most recent token and condition it on the same set, producing c. Use

    q = (7 p + c) / 8.

Restore the original total probability mass of the eligible IDs and leave every other probability unchanged. The count table uses 614,400 within-window transitions from the final training pass. No held labels or text enter the table. The geometric readout is the frozen [perpendicular change](../output-geometry/README.md) applied before mixing. It has 35,808 parameters and was trained separately from the counts.

For an eligible correct token y the change in log score is log((7 + c[y]/p[y])/8). For example, if p[y] is 1% and c[y] is 9%, q[y] becomes 2%. This saves log 2 nats. If c[y] vanishes, q[y] still retains seven eighths of p[y]. [Proof of the downside bound and its limits](../history-path/blend.md).

## Independent replication design

We fixed the weight, arms, decision rules and practical thresholds before scoring. We requested the first 40 open-access MED records per candidate ISSN in a fixed list of 40 from [Europe PMC](https://europepmc.org/), using January through March 2025 publication dates. We screened English CC BY abstracts, checked prior journal aliases, identifiers, titles and available author keys including unselected records from the previous sample, then checked text and token overlaps. Independent reconstruction and ordered replay yielded 255 papers in 38 additional journal clusters. There were no 16-piece matches across the 342,851 screened historical references. Shorter overlaps remained.

Each paper contributed a central 151-token crop, giving 38,250 next-token targets. Each journal contributed one to eight works. We use the entire denominator, including the zero gain on familiar targets. Roughly 72% of targets were eligible. Of the 255 papers, 247 were published in March. This is a convenience sample of additional journals. Publishers, topics and incidental prior exposure can overlap. There is little information about time transfer.

Each attention rule has 16 paired starts. The primary intervals use 100,000 paired resamples crossing training starts with whole journals. Papers have equal weight. We set percentile tails to 0.025/15 per side, required at least 13 of 16 starts to agree, and checked the direction after every individual journal deletion and under equal journal weights. Paper-only resampling is a sensitivity analysis. We required a point estimate above 30 millinats per target for a practically important count benefit and at least 3 for a practically important incremental readout benefit, alongside the statistical tests.

The seven tests for each rule compare the count mixture against base, unigram and uniform mixtures, and the combination against the count mixture, the geometric readout alone, and two mixtures whose learned readouts receive only the current token with or without absolute position. The last test compares the incremental readout gain between attention rules. These are tests of the output correction. They do not demonstrate a more efficient training procedure.

## What transferred?

![Count and geometric readout gains against the controls](transfer.png)

The count mixture saved **76.70 [68.19, 84.60]** millinats for dot and **79.15 [70.54, 87.15]** for radial against base. Adding the geometric readout saved a further **6.60 [5.10, 8.09]** and **6.59 [5.15, 8.03]** over counts. Both cleared the prespecified thresholds of 30 and 3, respectively. The combination beat the token-plus-position mixture by 2.55 [1.23, 3.82] and 2.88 [1.38, 4.26]. All fourteen within-rule tests passed across all sixteen starts. Intervals use paired journal and start resampling adjusted across fifteen contrasts.

Top-1 improved by only about 0.15 percentage points from base to both. Uniform mixing had the lowest Brier score for both rules. These metrics capture different changes in the predictive distribution. A log-loss gain can come from giving a rare correct token more probability even if it never becomes the top guess.

[Scores](confirmation.csv) · [Primary journal and sensitivity paper tests](confirmation-tests.csv)

## Can the network learn the same correction?

The following tests use the **original 256 development abstracts** with 150 targets each, 16 paired starts per rule. Other sources in the CSVs are descriptive. We kept the independent paper test separate. Each development family used 100,000 paired start and paper resamples with two-sided percentile tails of 0.025 divided by the number of tests, 13 of 16 consistent starts and all individual paper deletions consistent.

### A closer imitation can make worse predictions

We copied the same rank-16 readout and Adam state after 384 online updates. With the final base frozen, each copy trained for 128 steps on the same final-pass examples. One trained on the observed next token, one used 7/8 token label and 1/8 count probability, and one directly imitated the 7/8 base and 1/8 count distribution. The training count law included each example’s own transitions in this experiment. The count table was removed at inference for all three heads. We applied the same post-training projection. The comparison family had 14 tests.

| Training target | Smaller teacher KL, dot | Better log score, dot | Smaller teacher KL, radial | Better log score, radial |
|---|---:|---:|---:|---:|
| Label and count mixture | +2.04 | −0.73 | +2.06 | −0.68 |
| Direct imitation | +4.46 | −4.69 | +4.46 | −4.54 |

Each entry is a change from observed-label training in millinats per target. KL is computed on the eligible distribution with a zero contribution on familiar targets. A positive KL saving means the student got closer to the teacher. A negative log-score gain means it gave worse predictions on the actual text. Direct imitation increased loss by 4.69 [3.17, 6.15] and 4.54 [3.10, 5.93]. Neither objective passed the joint improvement criterion. These results constrain this late-stage procedure and budget.

[Why KL and prediction can diverge, with a Lean proof](teacher.md) · [Readout results](distill-scores.csv) · [Tests](distill-tests.csv)

### A gradient check for training the whole decoder

For a model distribution p conditional on eligible tokens, a count estimate c and a correct eligible token y, the mixture objective uses −log((7 p[y] + c[y])/8). With c independent of the model parameters, differentiating gives

    mixture gradient = (7 p[y] / (7 p[y] + c[y])) × ordinary conditional gradient.

If c[y] = 7 p[y], the conditional gradient is halved. If c[y] is very small, the gradient approaches its original value. The gradient for total eligible mass stays unchanged, as do all losses for familiar targets. In contrast, the soft-target objective replaces the eligible one-hot label with 7/8 of the label plus 1/8 of the entire count distribution. We checked both gradient formulas on 84 individual positions.

For each training rule, we updated the full model from the same initialization using 512 batches of 32 windows with 150 predictions each. We kept the optimizer, clipping, learning rate, data order and number of updates fixed. Training counts for a batch excluded its entire 512-window fold within the current pass. Other folds can include later training windows, so this is an offline experiment. At evaluation the optional table uses all training windows from the final pass. Neither test uses held labels to build counts. Equal optimizer steps do not imply equal cost.

[Formal gradient derivation](gradient.md). The coefficient bounds the conditional component alone. The full gradient also includes the change in eligible mass.

### Soft targets helped when training from the beginning

![Perplexity by training objective and inference table](training.png)

| Objective | Dot PPL | Dot PPL with table | Radial PPL | Radial PPL with table |
|---|---:|---:|---:|---:|
| H · ordinary label | 175.70 | 163.42 | 175.73 | 163.21 |
| S · soft targets | 167.67 | 159.37 | 167.25 | 158.85 |
| M · mixture likelihood | 225.92 | 185.96 | 226.02 | 185.80 |

Without an inference table, S saved 46.79 [41.62, 52.14] millinats per target for dot and 49.50 [44.03, 54.93] for radial against H. With the same table on both sides, S saved 25.09 [21.01, 29.32] and 27.08 [22.74, 31.38]. These tests adjust for twelve contrasts. Top-1 accuracy without counts moved only from 13.82% to 13.85% for dot and 13.87% to 13.91% for radial.

The table still mattered. S alone lost to H with counts by 25.65 and 24.45 millinats. M lost even with the table, costing 129.21 and 129.66 against H with counts. The derivative explains how the objective reduces pressure on certain tokens. It cannot by itself explain that loss.

The readout and full training experiments differ in parameter scope, stage, duration and how counts are estimated. They establish which procedures helped on the opened sample. They leave open whether plain label smoothing would work as well and whether the training gain transfers across journals.

[Full training results](jointtrain-scores.csv) · [Paired tests](jointtrain-tests.csv)

## Why can repeated spaces affect a predictor that excludes them?

In the final pass, 67,863 of 614,400 training transitions were consecutive ASCII spaces. All came from BillSum, and 64,226 fell in runs following a newline. These are observed text patterns. We have no basis to label them padding.

An immediate repetition is always ineligible. Removing its count from the row total has exactly zero effect after conditioning if we keep the number of distinct continuations and the fallback distribution fixed. The check passed to 1e−10. Rebuilding the fallback distribution changes how much probability many other tokens get, including after different predecessors.

On the 256 original abstracts, deleting the repeated-space count and recomputing both smoothing inputs saved 1.644 [1.198, 2.030] millinats for dot and 1.659 [1.208, 2.050] for radial. Updating only the fallback distribution gave the same savings to three decimals. Recomputing only the distinct count cost less than 0.0001 millinats for either model. Removing all repeated transitions added 0.112 and 0.113 beyond the space edit. Intervals adjust for fourteen tests. The new journal evaluation retained the original table.

The executed program differed from a later local copy by one count assertion. We verified the executed hashes and checked both counts independently on the reconstructed stream, including all 73,763 immediate repetitions. All original trajectories and reference scores reproduced.

[Derivation and Lean proof](repeat.md) · [Savings](repeat-scores.csv) · [Tests](repeat-tests.csv) · [Predecessor strata](repeat-strata.csv)

### What if the decoder receives no direct reward for repeated spaces?

We kept every input and dropped 268,936 of 2,457,600 target losses per training run, rescaling the rest to a batch mean. We compared dropping repeated spaces (R) against dropping the same number at random in each batch (U), dropping the same number at random within each window (B), and keeping every label (H). The omitted tokens can still influence predictions at later positions.

R beat both random controls under both rules. Compared with keeping all labels, savings without counts were 5.26 [−0.51, 10.95] for dot and 4.06 [−1.93, 9.71] for radial in millinats per target. With counts they were 5.33 [0.15, 10.34] and 4.10 [−1.06, 8.90]. Only dot with counts cleared all three comparisons after adjustment across twelve tests. This difference in test outcomes cannot establish an architecture advantage.

[Training results](format-scores.csv) · [Tests](format-tests.csv)

## Did training require the right predecessor?

The soft objective can help for at least two reasons. It can give credit to plausible continuations of this particular token. It can also discourage extreme confidence by spreading some weight across other tokens. We replaced the teacher while keeping the 1/8 weight, eligible set, training folds and 512 updates fixed. All original hard and soft trajectories, optimizer signatures and development outcomes reproduced.

| Training labels | Dot PPL without table | Radial PPL without table |
|---|---:|---:|
| H · observed | 175.70 | 175.73 |
| S · correct predecessor | 167.67 | 167.25 |
| U · uniform among eligible tokens | 169.07 | 169.19 |
| G · eligible token frequencies with Jeffreys smoothing | 167.47 | 166.98 |
| P · reassigned predecessor | 174.82 | 174.54 |

Relative to G, S saved −1.18 [−9.64, 6.97] for dot and −1.61 [−10.10, 6.55] for radial in millinats per target. Relative to U, it saved 8.33 [−6.56, 21.32] and 11.55 [−3.29, 24.40]. Neither comparison resolved with or without an inference table after adjustment for twelve tests.

S did beat P by 41.75 and 42.66 without the table. P assigns each predecessor another token’s row, keeping the same permutation across passes and attention rules within a start. This changes how frequently rows are used and can change confidence. Beating P alone leaves simple smoothing as a plausible explanation. The inference intervention on new papers has stronger evidence for the value of the correct predecessor.

[Smoothing scores](softcontrol-scores.csv) · [Tests](softcontrol-tests.csv)
