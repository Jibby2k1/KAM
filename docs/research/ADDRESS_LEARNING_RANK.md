# Better addresses did not improve next-token predictions

Explicit address supervision helps a frozen SmolLM2-1.7B
memory head find records that contain the correct next token.
A wider head recovered more of those records in this experiment.
The gains stopped at retrieval. Every arm calibrated to a
memory mixture at or below **0.01%**, and no arm reached
the development threshold for a fresh publisher test.

![Top-16 target coverage and full-dimensional query/key angles at four training checkpoints for dot and radial heads at ranks 16 and 64](../demo/address-learning-rank.png)

The lines show seed means. Shading spans three paired seeds.
The upper panels use only the calibration hosts.
The lower panels use the median principal angle between
learned query and key subspaces in 128 dimensions. A span
angle is a rotation-invariant geometric statistic. Its scale
depends on subspace dimension, so compare objectives within
each rank.

## Held development comparisons

| Rank | Score | Next-token training | True address labels | Shifted labels | Gain over next-token training |
| --- | --- | ---: | ---: | ---: | --- |
| 16 | Dot | 13.57% | 15.00% | 12.83% | +1.43 points |
| 16 | Radial | 13.55% | 14.78% | 12.52% | +1.23 points |
| 64 | Dot | 13.94% | 16.24% | 13.08% | +2.30 points |
| 64 | Radial | 13.92% | 16.33% | 12.99% | +2.40 points |

All cells score the same **23,680 tokens on 160 diagnostic
hosts**. The full bank contains a matching token on **59.86%**
of these tokens. For rank-64 radial, the retrieval gain is
**+2.40 [1.22, 3.86] points** over next-token training and
**+3.34 [2.18, 4.69]** over shifted supervision. Intervals
resample hosts and paired seeds and use simultaneous
95% coverage across the 16 controlled contrasts.

Rank-64 radial gains **0.000037 [−0.000114, 0.000225]**
nats per token over its next-token control and **0.000003
[−0.000136, 0.000188]** over the shifted-label control.
The development rule required at least **0.001 nats/token**
and **3 recall points** against each control. At a fixed
2.5% memory weight, all cells add loss. The diagnostic
native perplexity is **9.9294**. Loss effects of the
selected reads are too small to visibly change this score.

At rank 16, true supervision separates the query and key
spaces to a median angle near **6.45°**, versus **4.36–4.38°**
for next-token training. At rank 64 the corresponding
angles are **2.10–2.12°** and **2.00–2.03°**, even though
the wider heads improve retrieval more. For rank-64 radial
with true labels, removing the energy term changes the top
ranked record on **20.05%** of diagnostic targets. Its
coverage is only **0.09 points** above matched rank-64
dot with true labels. These measurements distinguish
changing the ranking from finding more useful records.

## Matched learning design

Each model starts from the same base checkpoint and
uses the [same causal memory records](CAUSAL_SUCCESSOR_READ.md).
It trains only the read head with 4,224 or 16,512 parameters.
The lower-rank initialization is a prefix of the wider
basis, and dot and radial start with identical scores within
rank. The rank comparison matches exposure and optimizer
schedule. The higher rank uses more arithmetic per score.

All 36 fits use 262,144 target exposures during 256
updates and the same top-16 forward read at training
and evaluation. True supervision increases softmax mass on
all matching successor records. Shifted supervision rotates
the same positive mask by 173 among the 751 records.
Every arm retains the correct next-token labels.
The validation split is partitioned by host, and dose
selection is frozen before the diagnostic half is scored.
The post-selection value rotation preserves address scores
and the full bank's token multiset. HiPerGator array
**55120018** completed all three seed tasks on RTX 6000
GPUs. Fresh publishers and the reserved head swaps were
outside this screen. [Aggregate results and trajectories](address-learning-rank-aggregate.json)

## Why dense address learning can miss a hard shortlist

Suppose there are (m) matching records and a size-(k)
shortlist misses every one. Each shortlisted weight is at
least as large as every matching weight. Write (p) for
the total matching mass and (s) for the shortlist mass.
Summing the pairwise comparisons gives (kp le ms).
Because the sets are disjoint and weights sum to one,
(s le 1-p). Therefore (p le m/(m+k)).

For ten matching records and a top-16 shortlist, up to
**38.46%** of the probability mass can be on matching
records before retrieval of even one is guaranteed.
Putting equal weight on those 26 records and zero elsewhere
attains this bound with an unfavorable tie break. A softmax
with finite scores can approach it. A dense auxiliary objective
can thus improve probability mass below this threshold
without changing the sparse read. Even after finding a
matching record, the reader must allocate enough mass to
the correct token to improve the next-token loss.
[Lean theorem](TopKTargetMass.lean) · [Compiler and axiom audit](TopKTargetMass.audit)
