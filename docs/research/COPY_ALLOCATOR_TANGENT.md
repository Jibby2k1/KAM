# What a feature change reaches in the copy allocator

The copy reader applies a bounded multiplier to the weight of
each occurrence. It averages those multipliers within lexical
classes and renormalizes so that the total copy weight for the
query stays fixed. Changes in the input features can partly
cancel during this operation.

Write $w_i$ for one occurrence's original copy weight,
$g(i)$ for its lexical class and $x_i$ for its feature vector.
Let $\mu_g$ be the copy-weighted mean feature of class $g$,
and let $\mu_q$ be the copy-weighted mean over the whole
query. At zero coefficients, the first-order weight change
along a coefficient direction $v$ is

$$4B w_i \langle \mu_{g(i)}-\mu_q,v\rangle,$$

where $B$ is the allocator's fixed bound. The factor $4B$
comes from differentiating the bounded exponential score
change at zero. The subtraction comes from renormalizing
within a query. Summing these directions over its occurrences
gives zero. Lean verifies these three steps.

A feature that varies inside a class while leaving its weighted
mean fixed makes no contribution to this first-order allocation
direction. Conversely, a feature constant within each class can
move copy mass if the constants differ across classes. The
class-centered fitting statistic used to select the SiLU scale
and the allocator derivative answer distinct questions.

On eight fitting batches per seed from the already qualified
web fitting stream, the 10× SiLU features change this weighted
derivative by **9.9–10.4%** of the dot derivative's RMS. The
1× change is approximately 1%. Numeric central differences
through the real copy allocator agree with the formula in
each seed. The analysis uses only frozen projections and fitting
features and excludes targets with only one allocation class.
It measures how the available update directions change before
learning and leaves the effect on prediction quality open.

![Both the within-class selection statistic and the allocator tangent diverge further from dot as SiLU inputs grow.](../demo/allocator-jacobian.png)

[Lean proof](CopyAllocatorTangent.lean) · [Axiom audit](copy-allocator-tangent-axioms.txt) · [Per-seed measurements](COPY_ALLOCATOR_TANGENT_RESULTS.json) · [Original matched reader experiment](MATCHED_ADDRESS_FEATURES.md)

## Matched 512-update prediction test

The fit-only threshold selected the fixed scale of 10 before
outcome scoring. Each of three seeds fitted six route
coefficients for each reader across 512 updates, starting at
identical predictions. All arms shared the frozen decoder,
copy support, value path and task exposure. HiPerGator job
55241919 completed all nine non-Bala cells and their saved
checkpoint hashes matched the scoring receipts.

| Frozen feature map | Memory-on perplexity | Gain over dot |
|---|---:|---:|
| Dot | 28.33375 | 0 |
| SiLU, original scale | 28.33377 | −0.001 [−0.001, 0.000] |
| SiLU, 10× scale | 28.33395 | −0.007 [−0.013, −0.001] |

Each cell scored the same 220,621 already opened development
targets from 256 hosts. Gains are millinats per target with
paired host intervals. The 10× arm also trails 1× SiLU by
0.007 millinats per target. It misses the positive 0.500
advancement margin against both controls. Memory-off predictions
match exactly. The larger scale changes which copy movements
the reader can express locally. These fitting directions did
not improve prediction with the tested frozen projections
and six fitted coefficients.

[Full matched endpoint estimates](SCALED_READER_RESULTS.json)
