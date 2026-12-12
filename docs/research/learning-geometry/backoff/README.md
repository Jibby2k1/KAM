# A longer match is useful when it leaves room for alternatives

**The best lookup used both a short and a long key.** On previously examined web text, always choosing the longest exact match lost 6.55 millinats per token against one-token copy at the same memory weight. Fitting a single blend gained 21.94 instead. Letting the blend vary with the evidence gained 23.35. Both steps also helped on APNIC and DataCite.

![One-token copy keeps several possible continuations. The longest exact match drops alternatives. Blending both improves on either rule across the three panels.](suffix-backoff.png)

## A specific failure we could fix

Imagine reading “in the …”. The earlier text contains “in the morning” once and “the garden” twice. One-token copy uses the words after “the”. A longer key uses only the continuation of “in the”. This helps when “morning” is correct. It can be expensive when “garden” is correct, because the memory vote for that word falls to zero. The frozen decoder still gives it some probability.

The experiment uses tokens, which may be pieces of words. We ask how much of the memory vote to delegate to the longer key. **The more the two votes disagree, the less the fitted rule trusts the longer one.** For two-token keys with only one exact match, the mean share given to the longer key fell from 95.7% at low disagreement to 18.4% at high disagreement. These weights depend only on the visible prefix.

![At the same memory weight, gains on tokens boosted by the longer match are outweighed by cases it eliminates. The fitted rule gives substantially less weight to the longer key when the two votes disagree.](suffix-disagreement.png)

The adjustment leaves the fraction assigned to memory fixed relative to one-token copy. On web, it kept 35.54 of the 49.07 millinats gained on targets that the longer key boosted. On the targets the longer key would have eliminated, it reduced the loss from 55.50 to 12.08. These are contributions averaged over the entire panel. A large part of the improvement came from preserving alternatives with just one fitted fraction. The extra fitted decisions made smaller, consistent gains.

## What changed when we held the weight fixed?

The longer lookup and one-token copy originally used different memory weights. In the highest confidence group, the longer lookup put 20% on memory, while one-token copy put 40% there for all three seeds. The first row below reproduces the original comparison. The next two rows hold that choice fixed. Gains are in millinats per target, with positive values favoring the longer lookup. Brackets show paired 95% intervals.

| Comparison | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Original comparison | +0.77 [−4.27, +5.95] | −8.48 [−13.10, −4.20] | −30.30 [−44.72, −18.51] |
| Both at the copy weight | −6.55 [−12.70, −0.21] | −7.73 [−13.51, −1.47] | −19.08 [−31.34, −6.80] |
| Both at the longer key’s weight | +6.04 [+0.54, +11.74] | +3.73 [−1.54, +9.57] | −3.16 [−13.02, +7.18] |
| Contribution from token choice | −0.26 [−6.05, +5.75] | −2.00 [−7.48, +4.05] | −11.12 [−22.15, +0.18] |
| Contribution from memory weight | +1.02 [−2.76, +4.71] | −6.48 [−11.12, −2.23] | −19.18 [−26.57, −12.80] |

The final two rows add to the original comparison before rounding. Each averages over the two orders in which the lookup and weight could be changed.

## What did narrowing the lookup remove?

Using the copy weight throughout, split the targets by whether the longer key raises or lowers their probability in memory. We divided each contribution by the total number of targets in the panel. The entries in each column sum to the common-weight effect before rounding. If the target is absent from memory or the two votes agree, the contribution is zero.

| Effect on the correct token | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Higher vote | +49.07 (1,838) | +47.42 (2,807) | +54.85 (1,727) |
| Eliminated from the vote | −55.50 (2,353) | −55.02 (2,692) | −73.82 (1,682) |
| Reduced, still positive | −0.12 (42) | −0.12 (47) | −0.11 (27) |
| Unchanged, present | +0.00 (29,394) | +0.00 (36,594) | +0.00 (19,749) |
| Absent from memory | +0.00 (20,372) | +0.00 (26,370) | +0.00 (13,711) |

Parentheses give target counts. These categories require the answer and enter only the analysis.

## Does the learned blend improve prediction?

These comparisons use the same copy weight except for the row against the original longer method. Positive favors the first method.

| Comparison | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Constant vs copy | +21.94 [+17.10, +26.99] | +19.88 [+15.50, +24.86] | +21.47 [+14.68, +29.14] |
| Constant vs longer | +28.48 [+25.48, +31.53] | +27.61 [+24.54, +30.76] | +40.56 [+31.75, +52.39] |
| Adaptive vs copy | +23.35 [+18.40, +28.50] | +23.32 [+18.64, +28.57] | +25.05 [+18.16, +32.73] |
| Adaptive vs longer | +29.89 [+27.08, +32.76] | +31.05 [+28.08, +34.13] | +44.14 [+35.03, +56.42] |
| Adaptive vs original longer | +22.58 [+18.36, +26.95] | +31.79 [+26.70, +37.55] | +55.36 [+43.08, +72.27] |
| Adaptive vs constant | +1.41 [+0.80, +2.00] | +3.44 [+2.78, +4.16] | +3.58 [+2.71, +4.41] |
| Adaptive vs length only | +1.19 [+0.64, +1.71] | +3.34 [+2.72, +4.00] | +3.46 [+2.69, +4.13] |
| Adaptive vs length and support | +1.05 [+0.52, +1.57] | +3.28 [+2.67, +3.93] | +3.45 [+2.71, +4.10] |
| Adaptive vs routing sham | +2.85 [+2.16, +3.51] | +4.95 [+4.22, +5.72] | +6.12 [+4.44, +8.04] |
| Adaptive vs slot rotation | +43.80 [+36.96, +50.89] | +47.12 [+40.04, +55.14] | +59.65 [+48.96, +71.84] |

## Perplexity and the cost of absence

Perplexity is the exponential of pooled next-token log loss averaged over the three decoder seeds. Lower is better.

| Prediction | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Frozen decoder | 35.576 | 40.067 | 48.125 |
| Original longer | 29.930 | 32.083 | 32.899 |
| One-token copy | 29.953 | 31.812 | 31.917 |
| Longer at copy weight | 30.150 | 32.059 | 32.532 |
| Constant blend | 29.303 | 31.186 | 31.239 |
| Length only | 29.297 | 31.183 | 31.235 |
| Length and support | 29.293 | 31.181 | 31.235 |
| Adaptive | 29.262 | 31.079 | 31.127 |

The adaptive blend can only redirect an existing memory vote. Every method using the one-token copy weight has the same penalty when the target is absent. These gains and costs are in millinats within each stratum.

| Panel | Present | Absent | Mean weight | Gain per hit | Cost per miss | All-target gain |
|---|---:|---:|---:|---:|---:|---:|
| Web | 33,627 | 20,372 | 14.01% | +411.45 | 161.26 | +195.38 [+164.53, +227.44] |
| APNIC | 42,140 | 26,370 | 13.67% | +508.49 | 152.66 | +254.01 [+219.97, +290.85] |
| DataCite | 23,185 | 13,711 | 14.62% | +782.24 | 150.23 | +435.73 [+366.47, +518.52] |

## What did the fitted rule learn?

The rule applies only where the votes differ. A larger percentage means more weight on the long vote, conditional on copying. The two disagreement classes split total variation at 0.5. Support counts matched slots before collapsing duplicate tokens.

| Key length | Matching slots | Disagreement | Fit rows | Seed 1101 | Seed 1102 | Seed 1103 |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1 | Low | 475 | 96.3% | 95.8% | 94.9% |
| 2 | 1 | High | 2,545 | 19.6% | 19.9% | 15.6% |
| 2 | 2+ | Low | 763 | 97.6% | 98.6% | 98.3% |
| 2 | 2+ | High | 1,968 | 28.8% | 29.2% | 24.8% |
| 3–4 | 1 | Low | 668 | 86.2% | 86.4% | 86.1% |
| 3–4 | 1 | High | 5,652 | 45.5% | 45.4% | 45.1% |
| 3–4 | 2+ | Low | 554 | 85.6% | 87.0% | 86.0% |
| 3–4 | 2+ | High | 6,451 | 43.1% | 43.1% | 43.1% |

Each constant-blend fit put 44.7%, 44.7%, 42.3% on the longer lookup, respectively. Groups with fewer than 128 informative rows inherited their parent weight.

## What was fixed before scoring?

All three decision rules passed on these previously opened panels.

* The constant blend had to beat both pure lookup rules using the copy weight on every web seed, with positive paired lower bounds and positive means on both publishers.
* The adaptive rule had to beat copy, the longer rule at both weights, the constant blend and both shams by at least 0.1 millinats on every web seed, with positive paired web lower bounds and positive publisher means. It also had to match copy’s absence penalty and beat the frozen decoder in mean loss on each panel.
* The disagreement feature had to clear the adaptive test and the same per-seed and interval requirements against its length-and-support parent.

The routing sham substitutes a fitted weight drawn from the fit frequencies for the same length class, keyed by the earlier bank and the four visible tokens. It preserves the available weights and length signal, with frequencies matched in distribution. A separate sham rotates the long-match weights by half the number of one-token candidate positions, keeping the copy distribution, number of selected slots and blend weight fixed. Duplicate tokens can make some exchanges ineffective.

## What this establishes

The evidence is for a lightweight **output lookup** attached to three frozen decoders. The fitted fraction learns when to keep alternatives. The transformer weights never changed. These results do not demonstrate improved pretraining, learned internal retrieval or generalization to unseen publishers. The extra penalty on absent tokens remains substantial.

Each decoder was replayed at step 8,832. The earlier bank spans 510–515 bytes just before the ordinary short prefix. Keys use up to four contiguous visible tokens immediately preceding the voted token. All repeated continuations retain their counts. If no key matches, use the bank’s token frequencies. The one-token control receives the same longest-match confidence bin as the longer lookup. The blend estimator uses 109,449 targets from 128 web fit hosts. A separate set of 57,173 targets from 64 web hosts reproduces the original mass calibration. New blend weights were fixed before that calibration. Both earlier endpoint scores were reproduced exactly. The grouped absence identities held within 1.4 × 10⁻¹¹ nats.

The evaluation panels contain 53,999 web targets on 64 other hosts, 68,510 APNIC targets on 44 publication dates and 36,896 DataCite targets on 31 dates. Intervals use 24,000 paired draws of whole hosts or dates, PCG64 seed 731952 restarted per panel. The draws preserve seed, method and group pairing. Targets weight the sampled groups. Intervals condition on three fitted models and the fixed randomization. They are exploratory and unadjusted. The panels had prior development use.

[Worked example and proof](SUFFIX_MATH.md) · [Aggregate results](BACKOFF.safe.json) · [NumPy lookup](suffix_backoff.py) · [Arithmetic checks](backoff_analysis.py) · [Comparison plot](plot_backoff.py) · [Disagreement plot](plot_disagreement.py)

With NumPy installed, run `python suffix_backoff.py` for a toy example. The same file provides feature extraction, fitting, calibration and grouped evaluation from tokenized rows and decoder target probabilities. Run `python backoff_analysis.py` for the aggregate checks. With Matplotlib installed, run the two plot scripts beside the aggregate. Rebuilding the intervals requires private group records. The aggregate uses copy and long for the two primary endpoints. The old_copy and old_long entries use the original longer-key mass.
