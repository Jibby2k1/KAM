# Stability of a fixed-bank write gap

Compare the same query before and after changing the prepared bank. Suppose its stock scores change by \(d_i\), with \(\max_i d_i-\min_i d_i \le \omega\). This shifts the stock row \(p\) to
\[
r_i=\frac{p_i e^{d_i}}{\sum_j p_j e^{d_j}}.
\]
The denominator gives \(r_i \le e^\omega p_i\) and \(p_i \le e^\omega r_i\), which imply \(\sum_i |p_i-r_i|\le e^\omega-1\). If the original values have norm at most \(V\) and change by at most \(\eta\), the head write moves by at most \(V(e^\omega-1)+\eta\). This bound holds for the same slot alignment and mask. A common score shift contributes zero to \(\omega\).

For dot scores, a Euclidean query cap \(\|q\|\le R\) and key drift \(\max_i\|k_i'-k_i\|\le\varepsilon\) imply \(\omega\le2R\varepsilon\) by Cauchy–Schwarz. For a fixed radial query with score \(-\|q-k_i\|^2/2\), each score changes by at most \((\|q\|+\max_i\|k_i\|)\varepsilon+\varepsilon^2/2\). These substitutions give separate error bounds for the affine family and the radial target. Lean checks the score-envelope and value-write steps.

For additively mixed heads, multiply each write bound by the original output map's Lipschitz constant and add the change in the output map evaluated on the changed write. For linear maps, this latter error is bounded by the operator-norm change times the changed write norm.

A reference lower gap \(g\) remains at least \(g-E_{\rm target}-E_{\rm write}\) when the target shifts by at most \(E_{\rm target}\) and the entire competing write family shifts by at most \(E_{\rm write}\) pointwise. A query cap is needed for the stated uniform estimate from key drift. The two-slot counterexample starts with coincident keys and values \(0,1\), so every query writes \(1/2\). Moving one key by any positive amount \(s\) lets the query \((\log 3)/s\) write \(3/4\) exactly. Uniform stability over unbounded queries would require additional geometric conditions.

The trained-bank diagnostic aligns slots, bounds score oscillation over the declared query ball, and compares the total perturbation with the reference gap in the same value norm. A positive remaining lower bound certifies a write separation in the real model. A nonpositive bound leaves the distance open.

Replay with Lean 4.23.0 and a built Mathlib v4.23.0 checkout.

```sh
sh check.sh /path/to/mathlib /absolute/path/to/lean
```

The replay compiles with warnings treated as errors and checks seven theorem statements against an audit containing only standard axioms.
