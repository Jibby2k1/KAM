# E047 · Outcome interactions with additive logits

Suppose a fixed example has finite class logits `x`, with cue increments `a` and `b`. The four conditions are `x`, `x+a`, `x+b`, and `x+a+b`. The gold-class logit cancels from the contrast

`NLL(x+a) + NLL(x+b) − NLL(x) − NLL(x+a+b)`.

For baseline class weights `pⱼ = exp(xⱼ)/Σᵢ exp(xᵢ)`, Lean verifies that the contrast is `log(Eₚ[exp(a)] Eₚ[exp(b)] / Eₚ[exp(a) exp(b)])`. Every expectation in the ratio is strictly positive. The contrast has the opposite sign of the baseline-weighted covariance of `exp(a)` and `exp(b)`. If each cue suppresses a different class set and both have positive expected suppression, the covariance is strictly negative and the contrast is positive. [Lean source](AdditiveLogitInteraction.lean)

| Generated base exp weights | Partitions in order baseline, A, B, both | Loss contrast | Strict gold win |
| --- | --- | --- | --- |
| 1, 3, 3 | 7, 5, 5, 3 | log(25/21) | no in all four |
| 2, 3, 3 | 8, 6, 6, 4 | log(9/8) | both only |

Each cue multiplies one distinct distractor by `1/3`. The first class is gold and stays unchanged. In the second row its joint-only win gives a hard-accuracy contrast of +1. The first row treats ties as strict failures. Exact rational arithmetic also checks a zero-contrast constant cue and a negative-contrast same-distractor pair. [Independent exact fixture](rational-fixture.json)

The identities apply to exact real-valued logits on a fixed finite nonempty class set and to the stated per-example contrasts. These witnesses show that positive outcome interactions alone cannot establish an interaction in the logit-generating mechanism. The certificate makes no estimate of the experimental logits or their degree of additivity in E180.

## Standalone replay

The 12 public results compile with warnings treated as errors on Lean 4.23.0 and Mathlib v4.23.0. The audit reports only `propext`, `Classical.choice`, and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
