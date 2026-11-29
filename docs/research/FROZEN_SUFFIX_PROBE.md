# Does the frozen reader encode evidence sufficiency in its response state?

Measure a linear readout on the same hidden state used to generate the first token. Use the three frozen evidence checkpoints and run both Flash and protected policies at 8K. The prompt contains no answer choices. The train set is the 54 quarantined exact support removals and the holdouts are the previously frozen 60 exact removals and 116 native pairs. Use the same late position and the same original vocabulary projection. Preserve both views and the exact token-envelope checks. [Direct generation fit](ANSWER_ABSTENTION_FIT.md) · [Frozen head theorem](FrozenHeadConvergence.lean)

For each seed and reader, compare an intercept-augmented linear probe over centered normalized hidden states with a one-feature probe using the visible log probability of the first abstention token. Fit both with the same exact full-batch logistic objective and positive ridge. Choose the ridge from the fixed grid on five train-only relation-family folds by log loss. Refit and report train accuracy, a numerical linear separability witness, and test balanced accuracy, intact acceptance, incomplete rejection, both-version correctness and within-pair rank. The 8K protected native rank is the primary signal. Require a five-point gain over the abstention-token probe, positive lower paired 95% bound, and at least two positive seeds. No predictor receives a submitted answer, the test labels, or the other context when making a single-view prediction.

A frozen-head gain tests whether the state contains linearly usable information. Report its classification separately from free generation. Strong train margins with weak native performance indicate that training-set separability is insufficient for transfer. Keep raw states private. Only fused metrics, scalar probabilities, numeric labels and artifact hashes leave the cluster.

## Matched HPG results

| Panel and reader | Abstention-token paired rank | Linear hidden-state paired rank | Paired difference |
| --- | ---: | ---: | ---: |
| Native 116, protected | 54.17% | 58.91% | +4.74 points [−0.69, 10.03] |
| Native 116, Flash | 71.84% | 77.30% | +5.46 points [−0.14, 11.25] |
| Clean exact deletion 36, protected | 57.87% | 64.81% | +6.94 points [−3.92, 17.65] |
| Clean exact deletion 36, Flash | 62.96% | 76.85% | +13.89 points [0.88, 26.47] |

The primary protected native rank missed both the +5-point effect threshold and positive lower interval. Its thresholded balanced classification accuracy was 52.44% with the scalar and 52.16% with the linear readout. Flash attained 61.35% thresholded balanced accuracy with the linear readout. The clean exact Flash effect is secondary. The intervals resample question families conditional on the three paired seeds.

An independent numerical Gram solve found a signed training margin of approximately 1 on every fit row in all six frozen policy-seed panels. The validation-selected ridge probe had 81.48–95.37% in-sample accuracy across the six, with a different objective from the interpolation witness. Those training results and the achievable held-out rank indicate how far linearly separable in-sample representations can be from native transfer. All results here are classification probes. [Complete metrics and fit controls](../../results/general_benchmarks_evidence_loss/frozen-suffix-probe-summary.json) · [Six numeric GPU receipts](../../results/general_benchmarks_evidence_loss/frozen-suffix-probe-outcomes.json.gz)
