# A reader can answer correctly by avoiding the requested name

Suppose each record carries a value of +1 or −1. If two are positive and two are negative, their sum is zero. To recover any one of them, **add the other three and reverse the sign**. A reader that systematically avoids the correct record can therefore get the answer right. This is an ambiguity in what the training examples reward.

![Paired starts across two training distributions](polarity.png)

## Test the shortcut

We trained small readers from scratch on four named records. In one condition the records came in opposing pairs. In the other, we sampled every bit independently. Each held query had to pass **all 16 assignments** of the same four names. A single mistake failed the query. The test crossed 32 held families, four sibling sets per family and four queried names per set. That gives 512 queries and 8,192 answers per run. The character positions and record boundaries were supplied. No parser was learned.

| Reader | Training values | Correct top address | Individual answers | All 16 correct |
|---|---|---:|---:|---:|
| Shared dot | Opposite pairs | 54.26% | 75.95% | 50.78% |
| Shared dot | Independent | 98.12% | 98.70% | 92.99% |
| Split | Opposite pairs | 58.39% | 78.05% | 56.49% |
| Split | Independent | 98.11% | 98.62% | 94.20% |
| Fixed character match | No training | 100% | 100% | 100% |

Each learned model had 3,888 scalar parameters. Both used dot-product attention. The shared reader adds the signed value embedding to the name before scoring and returning the record. The split reader scores the name alone and returns the signed value embedding. All four cells used the same 32 initializations, training names, example indices and 320 Adam updates per fit. The independent condition resampled training labels from the new record values. This changes correlations, diversity and the frequency of different assignments together.

Independent values improved all-pattern success by **42.21 percentage points** for shared dot [22.00, 62.75] and **37.71 points** for split [19.07, 58.17]. Both passed the ten-point test. Under independent values, split gained **1.21 points** [0.49, 1.96] over shared dot. This fell short of the required five-point lower bound. Intervals use 20,000 crossed paired resamples of starts and held families with 98.33% central coverage per contrast. They condition on one name inventory and training split.

## Why the sign matters

With the split reader, the output is a scalar gain times an attention-weighted sum of values. If the embedding vector is b and the readout is r, the gain is their dot product. When all bits agree, correct answers require positive gain. When every distractor opposes the target, the weighted sum in the target direction is twice the target weight minus one. Thus **positive gain and more than half the attention on the target are necessary and sufficient** for strict correctness on every pattern. This assumes the weights do not depend on the values. It does not apply to the shared reader. The [Lean proof](Polarity.lean) checks this criterion and the exclusion identity using [standard axioms](proof.log).

For the fixed control we score each record by twice the number of character positions matching the query. Every other record differs in at least one position, so the three competing exponential weights together are at most 3 exp(−2) times the correct weight. The correct record always has a majority.

A separate [paired sign intervention](PLAN.md) flipped the entire split readout vector when needed to set its initial sign while keeping its length. On 12 fresh families, 32 starts and opposite-pair training, positive initialization reached 76.25% all-pattern success against 15.17% for negative. The difference was 61.08 points [45.39, 76.74] with a paired 95% interval. Positive initialization still missed the 90% practical threshold. With independent training both reached about 97%. In the subsequent larger replication, 15 starts had negative initial gain. After paired-value training 11 shared and 10 split fits retained it. Independent training left none negative. This supports sensitivity to sign and supervision. It does not show that every low-performing model used uniform exclusion.

## Scope and reproduction

This synthetic study followed the [named settings experiment](../doc-binding/README.md). The small supervised readers are different models. The strongest result is about the distribution of training examples. Neither a KAM advantage nor a language pretraining improvement follows. A fixed rule is perfect here.

Read the [replication criteria](REPLICATION.md). With Python and NumPy, run the following in this directory. The first command runs four CPU processes. The report also runs directly on the included aggregate. The [plot](plot.py) uses Matplotlib.

```sh
bash replicate.sh python3
python3 compare.py
python3 verify.py
python3 report.py
```

For the earlier sign intervention run `python3 run.py` followed by `python3 analyze.py`. The first inventory check found only 192 unused suffixes, so the pilot was reduced to 12 held families before any fitting. A separate 16-character alphabet allowed the full 32 held families in the replication.
