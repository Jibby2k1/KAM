# Finite answer-order assignment

The proof formalizes conditional assignment on fixed potential outcomes. A score is a gold-minus-other margin after reversing the coordinate of the matching candidate swap. Strict correctness is an indicator of a positive margin. A zero margin is incorrect. The corrected margins share the same midpoint as exact two-view pooling. The score-offset lemma links this module to KAM's existing `docs/research/AnswerOrder.lean`, which already studies shared offset cancellation and guard inequalities.

If both individual orientations are correct, their mean margin is positive. If both fail, the mean margin is nonpositive. On the remaining cases exactly one succeeds, making the fair one-view success expectation one half. Thus the absolute per-case gap to pooled correctness is exactly one half times the strict-disagreement indicator, including ties. The signed gap can go either way. Averaging bounds its absolute value by half the panel's discordance fraction.

At common mirror marginal p, the difference from fair assignment equals (p − 1/2) times the mean signed mirror-minus-forward success response. Its magnitude is bounded by the discordance fraction times the absolute global imbalance. For a uniformly drawn fixed-size quota, index exchangeability supplies the hypothesized common marginal and the fixed total forces p to equal quota divided by panel size. This bounds a shift of conditional expectation. An individual realization can differ even at exact global balance.

For two readers with response vectors d and e on N fixed cases, shared assignment covariance contracts their responses against the centered orientation-bit moments. Under independent case assignments, this gives p(1−p) times their signed within-case response product summed over cases and divided by N². The bound replaces each signed product with the common-disagreement indicator. Under an exchangeable fixed quota with N greater than one, the off-diagonal moment is −p(1−p)/(N−1). The general contraction then also includes the signed product of panel sums. It can be nonzero even for readers whose orientation-discordant cases are disjoint. Covariance here describes fixed-panel randomization and does not imply that a deterministic hash is an independent coin or that the reader transfers to new items or checkpoints.

The exact integer/rational fixture independently enumerates strict margin cases, all 16 assignments on four cases, all 81 response profiles, each fixed quota and the independent fair law. It also verifies both two-case counterexamples in the preceding paragraphs. No participant rows, prompts, logits or model states are included.

## Replay

Use Lean 4.23.0, a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.10 or newer. The verifier checks source hashes, builds with warnings as errors, compares the axiom audit, and reruns the independent fixture.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
