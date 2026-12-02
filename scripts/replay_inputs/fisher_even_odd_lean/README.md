# Even and odd components of finite logit changes

This module formalizes the exact quadratic computation used in the E262 WikiText precision diagnostic. It imports the weighted covariance quadratic from KAM's `docs/research/ConditionalRouteFisher.lean`. The copied source is a verified dependency and its existing theorems are counted separately. Let `p` be fixed nonnegative class probabilities summing to one. Let `u` and `v` be logits at the positive and negative angular endpoints, each minus the same baseline logits. `V` is weighted variance around the frozen baseline probability vector.

For any nonzero radius `t`, write the even midpoint displacement `m = (u + v)/2` and the odd displacement `d = (u − v)/2`. The identity is

```text
( V(u / t) + V(v / t) ) / 2 = V(d / t) + V(m / t).
```

Centering is invariant to a common shift of the class logits in each view. The excess over the odd central-secant quadratic is the nonnegative midpoint term. That term vanishes for a common-shift midpoint at any radius. If every class satisfies `|mᵢ| ≤ t² B` for `t > 0`, then `V(m / t) ≤ t² B²`. The bound is sharp with two positively weighted classes of mass one half and midpoint displacements `+t² B` and `−t² B`. A fixed nonuniform midpoint can instead make the rate increase fourfold when the radius halves. The exact fixture tests that possibility separately from the bound's hypotheses.

The identity concerns finite quadratic covariance at a single probability vector. E262 separately measures the higher-order difference between symmetric predictive KL and the mean endpoint quadratic. This proof gives neither a sign nor a bound for that remainder. It does not assume a twice differentiable BF16 model, prove the midpoint envelope for CUDA kernels or identify an infinitesimal BF16 derivative. Numeric error in the model or readout is separate from exact real arithmetic.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.10 or newer. The verifier authenticates all source bytes, rebuilds the existing dependency and ten new public theorems with warnings as errors, checks the standard axiom audit and reruns the independently implemented exact-rational fixture.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
