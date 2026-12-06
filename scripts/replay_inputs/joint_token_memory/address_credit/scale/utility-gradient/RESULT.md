# Utility weights increasingly align with large address gradients

A training example receives a larger utility weight when one nominal correct-token vote would help the receiving prediction more. On the original correct-label checkpoints, those weights are all one at initialization. At 1.05 million training targets, applying them increases the score-gradient norm by **21.5%**. The root-mean-square norm of an ideal uniform shuffle of exactly the same weights increases by **4.6%**.

| Training targets | Utility norm / original | Shuffle RMS norm / original | Mean utility-to-original score cosine |
|---:|---:|---:|---:|
| 0 | 1.000 | 1.000 | 1.000 |
| 1,048,576 | 1.215 | 1.046 | 0.969 |
| 2,097,152 | 1.212 | 1.047 | 0.969 |
| 4,194,304 | 1.202 | 1.047 | 0.967 |
| 8,388,608 | 1.198 | 1.047 | 0.966 |

The squared norm depends on both the variation of the weights and where the large weights go. At the final checkpoint, the alignment of squared weights with squared row-gradient lengths accounts for **77.7%** of the extra squared norm. The centered product is positive in all 12 sampled batches at every measured checkpoint after initialization.

The replay uses the same first four training batches for each of the three archived seed orders at every checkpoint. Only the original correct-label checkpoints supply features. This CPU diagnostic uses a BF16 forward and FP64 analytic score derivatives. It neither estimates GPU update magnitudes nor measures held prediction. The shuffle line is the square root of the expected squared norm for an ideal uniform permutation, distinct from the mean norm or a particular shuffled batch. Seed bands show the observed range.

The [worked example](WEIGHT_NOTE.md) shows how two assignments of identical weights produce different squared norms. The [Lean proof](WeightAssignment.lean) verifies the factorization and centered sum. Both theorems compile with warnings treated as errors and use the [standard axioms listed in the audit](WeightAssignment.audit). All three CPU replay tasks in HPG array 54436524 completed.

- [Aggregate learning trajectory](gradient-probe-summary.json)
