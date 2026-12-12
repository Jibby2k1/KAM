# Can learning change without adding predictive capacity?

**Yes, in this small decoder.** We changed the way an attention head stores its parameters while keeping its starting predictions the same up to rounding. After training, its average prediction loss changed. Learning one extra number per head did not beat the best fixed rule.

![Learned coefficients and crossed training results](learning.png)

The left panel tracks six head coefficients in each of nine fits. The middle and right panels concern a separate experiment with fixed coefficients. The point on the right for each seed is the difference between the two effects in the middle. The blue diamond is their average difference. On arXiv, for example, the average favors changing coordinates while four seeds favor changing the starting function.

## Why an extra number can leave capacity unchanged

A query q scores a key k by their dot product minus λ times half the squared length of k. All heads also divide by the square root of the head dimension. At λ = 0 this gives dot attention. At λ = 1 the score differs from negative half squared distance by a query constant that cancels in softmax.

For positive λ choose r = √λ. Then

    (q / r) · (r k) − ‖r k‖² / 2 = q · k − λ ‖k‖² / 2.

For example, starting at λ = ¼, double the queries and halve the keys. The dot product stays fixed and a unit penalty on the new keys reproduces the old score. This works because the model has untied affine projections, including their biases. Zero penalty, shared projections and normalized keys need separate arguments.

An optimizer still sees different parameters. A unit change in a small weight can have a much larger proportional effect than the same change in a large weight. The [worked derivation](DERIVATION.md) shows how a redundant parameter changes a plain gradient step. [Five Lean results](Gauge.lean) verify the score identity and algebra of the resulting rank-one operator. The [axiom audit](Gauge.audit) uses only standard axioms. The differentiation, AdamW behavior and data findings are outside those proofs.

## First experiment · Learn a coefficient

The decoder has two attention blocks, three heads each, width 96 and 635,742 parameters. We trained from scratch for 512 AdamW steps of 32 windows, one pass through 16,384 FineWeb-Edu windows. The S encoding keeps spaces separate. We used the same initialization and data shuffle within each seed. The learned arms both start at λ = ½. One learns λ = ½ exp(θ) per head. The other multiplies the entire midpoint score by exp(θ). Each adds six parameters initialized to zero. The first predictions were identical on the fixture. The learned penalty averaged 0.5167 at step 512.

**Native token perplexity** is the exponential of pooled mean token NLL across nine fits. Lower is better. Each source has 3,072 windows in 768 groups. The suffix counts are per fit.

| Source | Tokens | Bytes | Dot | Fixed 1 | Fixed ½ | Learned penalty | Learned inverse temperature |
|---|---:|---:|---:|---:|---:|---:|---:|
| FineWeb-Edu | 231,456 | 423,342 | 25.924 | 25.680 | 25.749 | 25.748 | 25.748 |
| C4 | 230,722 | 412,434 | 26.884 | 26.655 | 26.733 | 26.733 | 26.732 |
| arXiv | 222,957 | 397,183 | 40.491 | 40.443 | 40.541 | 40.551 | 40.536 |
| PubMed | 221,640 | 404,491 | 37.579 | 37.409 | 37.560 | 37.567 | 37.553 |

The primary measure is suffix token code length per byte. The learned penalty cost an extra 2.350 [2.101, 2.616], 2.162 [1.902, 2.428] and 3.321 [3.027, 3.607] millibits per byte against fixed 1 on C4, arXiv and PubMed. It beat fixed 1 in 0, 2 and 2 of nine starts. Against fixed ½ it saved 0.002, −0.200 and −0.140. The rule required lower limits above one millibit saved and at least eight positive starts against all four controls on each of the three sources. **Failed.** This tests learning from ½ under the stated schedule. It leaves learning from other starting values unresolved.

## Second experiment · Separate the starting function from the coordinates

For each seed we crossed two initial scoring functions f with two fixed training coefficients c, each ½ or 1. To start with function f while using c, multiply the initial key map by √(f/c) and divide the query map by that number. We changed both weights and biases. Across the crossed starts the maximum initial logit difference on a fixed 16 × 32 training fixture was below 1.2 × 10⁻⁶. Each model trained independently after that. Rounding differences can accumulate.

For each starting function, compare final loss at the two values of c. Average those two differences to get the coordinate contribution. Repeat with the roles reversed for the starting contribution. These add exactly to the observed savings of fixed 1 over fixed ½. They split the interaction equally. Other decompositions need not allocate it the same way.

| Source | Starting contribution | Coordinate contribution | Coordinate minus starting | Seeds favoring coordinates |
|---|---:|---:|---:|---:|
| C4 | 0.748 | 1.605 | 0.857 [0.619, 1.106] | 7/9 |
| arXiv | 0.553 | 1.409 | 0.857 [0.598, 1.106] | 5/9 |
| PubMed | 1.354 | 1.827 | 0.473 [0.237, 0.703] | 6/9 |

All entries are millibits per suffix byte. The average coordinate contribution was larger on every source. Neither component met the requirement of positive lower limits and eight positive starts for both the component and its lead on every source. **No consistent winner.** This comparison includes clipping, weight decay and AdamW together. It does not isolate which of them matters.

## Third experiment · Undo the coordinate change in AdamW

[Compensating the optimizer](TRANSPORT.md) brought the training losses back together. Mean absolute differences in final held code length fell by more than 99.999% on each source. That measures recovery of the original model’s loss. It does not imply better accuracy.

## Evidence and scope

All panels had been examined previously. FineWeb-Edu is descriptive. We used seeds 8711–8713 and 13001–13006. Each changes both initialization and data order. Each experiment used 12,000 paired bootstrap draws per source over host or paper groups, with both tails at 0.025/12 for its 12 planned contrasts. Intervals condition on the fitted seeds. They cannot establish consistency across training runs. These are small radial-attention ablations. No general KAM or independent transfer win follows.

HPG jobs 55378942 and 55379304 completed 45 and 18 fits respectively on L4 GPUs. Three historical dot and radial pairs reproduced the original hashes at steps 0, 128 and 512, all training losses and every evaluation window loss exactly. The [aggregate data](combined.json) include seed costs, NLL, perplexity, trajectory multipliers, centered score RMS and conditional contrasts. For each arm the path axes are seed, checkpoint, block, statistic (multiplier then RMS), head. Run [check.py](check.py) to verify the summaries and [figure.py](figure.py) to reproduce the chart. Raw texts and training tapes are excluded.
