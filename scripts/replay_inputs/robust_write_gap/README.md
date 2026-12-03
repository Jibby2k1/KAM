# Stability of a fixed-bank write gap

Compare the same query before and after changing the prepared bank. Suppose its stock scores change by (d_i), with (max d_i-min d_i le omega). This shifts the stock row (p) to the normalized tilt (r_i=p_i e^{d_i}/sum_j p_j e^{d_j}). The denominator gives both (r_i le e^omega p_i) and (p_i le e^omega r_i), and these imply (sum_i |p_i-r_i|le e^omega-1). If the original values have norm at most (V) and change by at most (eta), the corresponding head write moves by at most (V(e^omega-1)+eta). The bound uses the same slot alignment and mask. A common score shift contributes zero to (omega).

For dot scores, a uniform Euclidean query cap (|q|le R) and key drift (max_i|k_i'-k_i|learepsilon) imply (omegale2Rarepsilon) by Cauchy–Schwarz. For a fixed radial query and score (-|q-k_i|^2/2), each score changes by at most ((|q|+max_i|k_i|)arepsilon+arepsilon^2/2). These substitutions give separate error bars for the affinity family and the radial target. The current Lean file checks the score-envelope and value-write parts directly.

For additively mixed heads, add their individual write bounds after multiplying by the original output-map Lipschitz constants. Add the change in each output map evaluated on the corresponding changed head write. With linear maps this last error is bounded by the operator-norm change times the changed write norm.

A reference lower gap (g) stays at least (g-E_{m target}-E_{m write}) after changing the target and the whole competing write family pointwise. A norm cap on the competing queries matters when deriving the uniform write bound from key drift. The two-slot counterexample has both keys coincident and fixed values (0,1). It initially writes (1/2) for all queries. Moving one key by any positive amount (s) lets the query ((log 3)/s) write the target (3/4) exactly. Thus uniform key stability over all unbounded queries requires additional geometric hypotheses.

The diagnostic to apply to a trained bank pairs or aligns slots, measures score oscillation over the declared query budget, and compares the summed perturbation bound with a certified reference gap in the same value norm. A certificate at that step would establish a positive write distance. A nonpositive relaxed bound leaves the distance unresolved.

Replay with Lean 4.23.0 and a built Mathlib v4.23.0 checkout.

```sh
sh check.sh /path/to/mathlib /absolute/path/to/lean
```

The replay compiles with warnings treated as errors and checks seven theorem statements against an audit containing only standard axioms.
