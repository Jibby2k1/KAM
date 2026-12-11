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
