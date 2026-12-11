# When should a copy branch add probability?

For an exact candidate string, let (p) be its current probability under the frozen model and (q) its true chance of being the observed continuation for this prefix. A copy mixture with weight (alpha) gives the candidate probability (r=p+alpha(1-p)). It reduces every other outcome by the factor (1-alpha). The expected log-score gain depends on two events, whether the candidate is correct or incorrect.

[
G=qlog(r/p)+(1-q)log((1-r)/(1-p)).
]

Matching (r) to (q) maximizes the expected log score. A copy mixture can only raise the native candidate probability, so for interior probabilities its optimal weight is (max(0,q-p)/(1-p)). The Lean proof gives the log-score comparison, the no-gain result when (qle p), and the exact mixing coefficient when (qge p). [Proof](CopyExcess.lean) · [Axiom audit](CopyExcess.audit)

![Optimal positive copy weight as a function of current candidate probability and its estimated correctness](../demo/copy-excess.png)

Suppose a source-based forecast puts the candidate at 70%. A native probability of 20% calls for a 62.5% copy weight to reach 70%. A native probability of 80% calls for zero weight. Both examples share the same source forecast. What changes is how much probability the frozen model already assigns to the proposed string. The formula assumes access to the true conditional (q). Using an estimated (q) requires a held prediction and miss-loss check.
