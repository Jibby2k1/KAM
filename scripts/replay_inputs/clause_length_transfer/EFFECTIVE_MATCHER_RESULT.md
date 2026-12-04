# Training aligns the effective covariance matcher with its known teacher

The 270 trained coefficients combine into one $4\times4$ bilinear matrix. Matrix-level geometry stays unchanged under factor reordering or reciprocal rescaling. For each of 12 saved fits and four label budgets, we extract that matrix and decompose it relative to the task's two known cue directions. The independently reproduced diagnostic has 36,864 families per role and gives the same strict decisions on every family using the original FP32 branch and the FP64 matrix reconstruction. The largest margin difference is $2.83\times10^{-5}$. [Prospect](EFFECTIVE_MATCHER_PROTOCOL.md) · [Derivation and exact radius](EFFECTIVE_MATCHER_DERIVATION.md)

| Distinct labels | Mean teacher cosine | Mean teacher coefficient | Unseen strict | Teacher projection only | Current readout on initial factors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.68715 | 0.2484 | 66.28% | 74.02% | 64.21% |
| 512 | 0.94766 | 1.7453 | 87.82% | 98.04% | 75.18% |
| 2,048 | 0.99891 | 13.7909 | 99.86% | 100.00% | 77.64% |
| 8,192 | 0.99962 | 31.9334 | 99.96% | 100.00% | 76.79% |

The initial model is the stock score alone, with **50.03%** strict accuracy on the unseen diagnostic role. Its zero effective matrix has no direction. Mean teacher alignment reaches 0.99891 by 2,048 labels. The teacher coefficient more than doubles again by the final age. Absolute nuisance RMS grows from 0.279 to 0.884 across the four checkpoints while teacher RMS grows from 0.176 to 22.61, averaging the twelve unseen fit-level RMS values. This explains why a branch can grow in both target and nuisance amplitude while becoming more selective in angle. The median of the per-fit median Frobenius radii across correct families grows from **0.074 to 4.050**. This radius measures the smallest change to the effective matrix that reaches a tie for a fixed family and stock margin.

The teacher projection uses the known generated answer rule and preserves the fitted teacher coefficient and original stock. It measures the effect of deleting orthogonal components. Exchanging learned factors for the initial factors keeps the learned readout weights fixed and yields a final drop of **23.17 points**. Its effect depends on the factor coordinates. Every original random dictionary has numerical rank 16 of 16, with condition number **6.72–11.61**. Feature learning changes the score reached by this optimizer even though the initial span already supports it. A separately trained frozen-dictionary control can test whether feature updates are necessary for the observed learning curve. [Registered retraining control](../clause_covariance_parameterization/PROTOCOL.md)

The uncompressed aggregate SHA-256 is `56ee1a44df5a8a307564b127d7c6ded39d8ebfa18e05c27fdbf62f50cc40d1e7` and reproduced byte for byte on the two independent analysis invocations. [Code](effective_matcher.py) · [Generated fixture](fixture_effective.py) · [Full aggregate](effective-matcher.safe.json.gz)
