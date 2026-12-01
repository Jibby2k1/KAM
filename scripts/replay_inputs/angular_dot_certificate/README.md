# Angular certificate for dot-product sign

Take observed vectors \(x,a\) and proposed true vectors \(x',a'\). Suppose \(\|x'-x\|\le r<\|x\|\) and \(\|a'-a\|\le s<\|a\|\). The strict radius guards make all directions nonzero and give the acute caps

\[
\angle(x,x')\le \arcsin(r/\|x\|),\qquad
\angle(a,a')\le \arcsin(s/\|a\|).
\]

The proof derives the triangle inequality for nonzero-vector angles using unit-vector normalization, decomposition along the middle vector, and Cauchy–Schwarz. Applying it in both directions bounds the change in the observed angle by the sum of the two half-angles. The dot-product sign is therefore preserved whenever

\[
\arcsin(r/\|x\|)+\arcsin(s/\|a\|)
< |\angle(x,a)-\pi/2|.
\]

The right-hand side also equals \(\arcsin(|\langle x,a\rangle|/(\|x\|\|a\|))\). The proof verifies both strict signs and excludes the right-angle boundary through the strict clearance check. An explicit tangent example in the real plane attains a single cap. [Lean source](AngularDotCertificate.lean)

For the anchor scorer, this angular check can be applied separately to the query dot and to the key-difference dot. Preserving both factor signs preserves the rank. The proof concerns exact real inner-product geometry. Numerical rounding and the quality of estimated perturbation radii require separate checks. [Factorwise anchor certificate](../anchor_margin_stability/README.md)

## Verification

Lean 4.23.0 verified nine theorems with warnings treated as errors. The audit uses only standard axioms. The checker builds the pinned Mathlib angle module into a fresh overlay when it is absent from the local cache. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/angular_dot_certificate/check.sh "$mathlib" "$lean" "$lake"
```
