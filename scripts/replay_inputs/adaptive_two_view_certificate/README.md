# Adaptive two-view margin certificate

Write \(s\) for a reference aligned margin, \(m\) for the initial two-view margin, \(q\) for a proposed error bound, and \(f\) for the fallback score. If \(\lvert s-m\rvert\le q\) and \(\lvert m\rvert>q\), then \(s\) and \(m\) have the same strict sign. An equality boundary \(\lvert m\rvert=q\) admits the reference tie \(s=0\). For a nonzero initial margin the strict guard is necessary for agreement over every allowed reference in the interval. For one particular direction \(t\in\{-1,+1\}\), a strictly positive oriented margin is guaranteed over this interval exactly when \(tm>q\), assuming \(q\ge0\). [Lean source](AdaptiveTwoViewCertificate.lean) · [Existing scalar bounds](../../../docs/research/AnswerOrder.lean)

The adaptive rule returns \(m\) when the guard passes and \(f\) otherwise. It preserves the reference's positive, negative, and tied decisions when accepted rows satisfy the initial error bound and deferred rows use a decision-preserving fallback. Replaying the exact reference is sufficient. A staged fallback can be certified by its own error budget and strict margin. When stage outputs use the same four values as the reference, two equal-sized stage means combine to the exact full mean. For changed values, the two stage mean-error bounds average to a bound for the staged score. Real BF16 model evaluations in separate batches of two can differ from a single batch of four. Their decision agreement or error must be established independently, as must raw numerical parity.

For a pair of source sentences, define its discrepancy as the maximum of the two initial absolute errors. A valid bound on that maximum covers both sentences, allowing each to make its own acceptance decision with the common threshold. With a safe fallback for each deferred source, the adaptive rule preserves both source decisions and strict paired exact match. The proof also gives an explicit failure when the initial error is bounded and the selected fallback reverses the decision.

For any fixed table of \(n+1\) pairs with \(n>0\), hold out each pair in turn and set its threshold to the maximum of the other \(n\) pair discrepancies. With a decision-preserving fallback, at most one holdout can disagree with the reference on either source. This is a deterministic count. Its probability interpretation is a marginal upper bound of \(1/(n+1)\) for a uniformly assigned holdout, or under exchangeability of whole pairs within a fixed family and a fixed scoring setup. The exchangeability and fallback assumptions are separate from the checked program arithmetic. [Grouped order statistic](../grouped_calibration_order_statistic/README.md)

## Verification

Lean 4.23.0 compiles the extension and its three pinned dependencies with warnings treated as errors. The seventeen-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/adaptive_two_view_certificate/check.sh "$mathlib" "$lean" "$lake"
```
