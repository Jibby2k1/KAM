# Role and layout pooling

Consider four real score margins from two role orientations and two candidate layouts. Every margin must already be aligned to the same decision convention. Index the canonical and flipped states as \(r,\ell\in\{+1,-1\}\). The existing quartet expansion expresses the four margins as
\[
m_{r,\ell}=s+r\,b_r+\ell\,b_\ell+r\ell\,i.
\]
Here \(s\) is the arithmetic mean of all four views, \(b_r\) and \(b_\ell\) are the main effects, and \(i\) is one quarter of the alternating interaction contrast. [Quartet expansion](../../../docs/research/EvidenceBinding.lean)

The two diagonal means are \(s+i\) for the canonical–canonical and flipped–flipped cells, and \(s-i\) for the other pair. Each cancels both main effects. Averaging both roles at a fixed layout retains \(\ell b_\ell\), and averaging both layouts at a fixed role retains \(r b_r\). [Lean source](RoleLayoutPooling.lean)

The weaker and stronger diagonal means are exactly \(s-\lvert i\rvert\) and \(s+\lvert i\rvert\). Both are strictly positive exactly when \(\lvert i\rvert<s\). With positive full mean, equality gives one zero margin and one margin of \(2s\). A larger interaction makes one diagonal strictly negative while the other stays positive.

For arbitrary real margins, any fixed pair of chosen cells admits two tables with identical observed values and full means \(+1\) and \(-1\). The proof also permits the second cell to be chosen deterministically using only the first observed margin. Thus two sampled margins alone cannot certify the full strict sign without a restriction on the unobserved margins. These are exact identities and worst-case statements about aligned scores on one quartet.

## Verification

Lean 4.23.0 compiles both modules with warnings treated as errors. The eleven-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/role_layout_pooling/check.sh "$mathlib" "$lean" "$lake"
```
