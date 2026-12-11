# Learning a smaller coordinate system for contextual routing

The frozen decoder can recover most of its older-context benefit
with four dynamically selected keys per head. A static set of
four retains much less. We test a different form of compression:
reduce the number of coordinates used to rank the same older
records, while preserving exact contextual values.
[Exact key-budget study](KV_CONTENT_KEYS.md)

## Learn the coordinates on disjoint hosts

Keep the original first key, recent tokens, and exact contextual
values. Score the other 63 old keys after projecting the
frozen 64-coordinate query and key to rank 4, 8, 16, or 32.
Fit each head and layer on 48 training hosts. Evaluate ranking
on 32 disjoint calibration hosts. Compare a fixed random
orthogonal basis, query principal components, and an asymmetric
fit weighted by separate query and centered-key covariances.

For a frozen pair, let the projected score replace $q^T k$
with $q^T M k$. With independent query and centered-key second
moments, the expected squared score error is the squared
Frobenius norm of $C_q^{1/2}(I-M)C_k^{1/2}$. The weighted basis
takes a truncated SVD in those coordinates and maps both factors
back to the original coordinates. Real queries and keys share
their context, so the moment product is a training approximation.
The held rollout evaluates the actual ranking.

The weighted rank-16 fit recovers **78.0% of native top-four
identities** and **94.7% of native top-four old attention mass**
on calibration. Query PCA reaches 74.8% and 93.0%. The matched
random basis reaches 30.3% and 49.6%. The exact shortlisted
identities change more than the mass they collectively recover.

## Held ordinary prediction

The rank-16 weighted reader improves over first-key-only and a
matched random rank-16 basis on all four sources. The full-rank
four-key reference is an exact replay of the prior scores.
The stricter predeclared rule requires the lower 95% paired
confidence bound to stay above a 2 millinat loss increase versus
exact headwise ranking. New Zealand and UK reports miss that rule.

| Held source | Rank-16 gain over first-key-only | Rank-16 gain over exact headwise four | Gain over query PCA at rank 16 |
| --- | ---: | ---: | ---: |
| Web | +42.31 [28.03, 64.34] | −0.56 [−1.48, 0.34] | +0.19 [−0.61, 0.96] |
| New Zealand | +63.11 [46.57, 82.69] | −2.03 [−3.66, −0.38] | +0.15 [−0.66, 1.09] |
| USDA | +48.26 [33.01, 64.52] | +0.04 [−1.42, 1.44] | +0.77 [−0.51, 2.06] |
| UK National Audit Office | +64.56 [47.45, 82.30] | −1.89 [−4.06, 0.15] | +0.77 [−0.10, 1.71] |

Units are millinats per token. The covariance-weighted basis
improves ranking metrics over PCA on calibration, with unresolved
next-token loss differences versus matched PCA. Weighted ranks
4 and 8 retain useful predictive signal and incur larger loss
penalties. Rank 32 also misses the strict margin on UK. The
current rollout still computes every contextual K/V and has
no measured efficiency improvement.
[Calibration metrics and held paired scores](kv-context-routing-rank.json)

![Native key recall, retained mass, and held loss cost of fitting a routing projection](../demo/kv-context-routing-rank.png)

The dashed line is the predeclared acceptable degradation. The
small left-panel rank changes are measured before any held
shortlist intervention. The right panel measures ordinary loss
inside the full masked decoder.

## Independent NASA report check

Apply the same frozen rank-16 basis to NASA Inspector General
technical audit reports. The tape uses the pinned tokenizer and
an exact overlap audit. It was used earlier in the project and
does not enter this fit or calibration. Four windows cross an
extraction boundary inside the scoring span and were omitted by
a rule fixed before scoring. The remaining **5,632 tokens in
44 windows across 12 reports** are contiguous.

Weighted rank 16 gains **74.15 [44.00, 109.76]** millinats per
token over first-key-only. It beats the rank-matched random
basis and trails exact four-key selection by **3.44 [1.03,
6.29]**. This replicates a useful predictive signal and fails
the 2 millinat preservation rule. Matched query-energy PCA gains
75.71 millinats per token on this source versus 74.15 for the
weighted fit.
That difference is descriptive.
[Independent NASA audit result](kv-context-routing-nasa.json)

## Reproduction record

HiPerGator job 55180195 fits and calibrates the projected bases.
The calibration receipt seals the basis digest before scoring.
Jobs 55180504 and 55180581 run four held panels and grouped
aggregation. Job 55180859 renders the figure. The exact headwise
four reference is reproduced bitwise in each held panel.

Job 55180827 runs the independent NASA replication.
