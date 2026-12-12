# One previous token is sufficient for the spacing pattern

![Bigram comparison](comparison.png)

The fixed bigram has one row per previous token. It has no attention or persistent state. Its conditional distribution mixes observed transitions with ten prior counts following a smoothed unigram. The intact histogram target comes from exactly the same cutoffs as in the neural experiment. The control tests whether the effect can occur with a local predictor. The models have different capacity, fitting algorithms and smoothing.

## What changed

All numbers are spaced minus compact differences in the advantage of adding the first-byte objective, measured in millibits per suffix byte. Uncalibrated for all models. The comparison uses the original touched data with 2,304 windows per source. The neural rates average nine paired starts and both architectures. We use equal encoding and source weights.

| Model | Web | Science |
|---|---:|---:|
| Neural | +15.44 | +15.88 |
| Bigram with measured exposure | +23.19 [22.44, 23.97] | +22.08 [21.44, 22.76] |
| Bigram with fixed weight | +20.37 | +19.17 |

The two registered bigram intervals use 20,000 paired whole-group draws with two-sided Bonferroni adjustment. The measured-exposure table reproduces the sign in both domains. The fixed-weight control does too. Editing only the history changes the bigram contrast by less than displayed precision here. This is an empirical property of these edits. In general the first scored prediction can depend on the last token of history.

## Why this works

At a fixed predecessor, let p be the ordinary next-token law. Let P be its distribution over first bytes, r the empirical byte histogram, a the ordinary weight including smoothing, and b the auxiliary weight. The new optimum has byte probabilities

    M = (a P + b r) / (a + b).

For a token i starting with byte c, set its new probability to p(i) M(c)/P(c). This redistributes total probability across groups and leaves relative odds inside each group unchanged. Only the first term in the ordinary log loss, the byte loss, changes. The weighted byte cross-entropies combine into one cross-entropy at M. A tangent bound on log shows that M minimizes it. The positive prior ensures support.

[Lean](Optimum.lean) verifies the combination identity, tangent inequality, minimizer statement for the normalized positive law and the within-group ratio identity. [Axiom audit](Optimum.audit) · [50 differentiation checks](check.log) · [Protocol](bigram-PLAN.md) · [Raw scores](summary.json). The proof concerns table optimization. Neural optimizers need not preserve the conditional odds. In fact the earlier neural study saw a within-group penalty. The interpretability question is which part of neural behavior is left unexplained by this frequency correction.
