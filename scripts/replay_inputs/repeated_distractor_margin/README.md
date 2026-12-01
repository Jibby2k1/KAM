# Predict a repeated-distractor failure from signed record scores

Let \(A\) be the matched record's signed contribution and \(B\) the signed contribution of each identical unmatched record. With \(n\) such fillers, the signed sum is \(A+nB\), and the mean is \((A+nB)/(1+n)\). For \(B<0\), the decision stays strictly positive exactly while \(n<A/(-B)\). This determines the adjacent integer crossing, including a tie exactly at the boundary. The denominator is positive for nonnegative counts.

For a confidence threshold \(t\) above \(B\), the normalized mean drops below it exactly when \(n>(A-t)/(t-B)\). When \(B<0<t<A\), this threshold is reached before the strict decision reversal. Greater numbers of identical fillers decrease the mean when \(B<A\). For non-identical fillers, a uniform lower bound \(B\) gives the worst-case sum \(A+nB\), attained by repeating the lower-bound contribution.

These statements are exact for the additive score and fixed per-record contributions. They give a testable prediction when the head's observed record scores satisfy those premises. A finite-precision replay checks predictions at neighboring counts. [Frozen learned-head extrapolation](../generated_voice_atomic_extrapolation/README.md)

## Verification

Lean 4.23.0 and the pinned Mathlib v4.23.0 compile with warnings as errors. Nine theorem statements use standard axioms. [Source](RepeatedDistractor.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/repeated_distractor_margin/check.sh "$mathlib" "$lean" "$lake"
~~~
