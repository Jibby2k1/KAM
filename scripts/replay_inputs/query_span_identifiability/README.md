# What the observed query span identifies

Let \(W\) be an unrestricted real linear first query layer and \(S\) the span of the observed query vectors. Two layers with the same observed activations agree on all of \(S\). For \(u\perp S\), adding the rank-one map \(x\mapsto\langle u,x\rangle v\) preserves those activations exactly. Every fixed downstream function of the input and the first-layer activation therefore agrees there, including nonlinear maps, normalization, and scores for the same keys. [Lean source](QuerySpanIdentifiability.lean)

If \(\langle u,q\rangle\ne0\), choosing \(v=\delta/\langle u,q\rangle\) changes the first-layer activation of \(q\) by exactly \(\delta\). In finite dimensions an off-span query supplies \(u=q-P_Sq\), whose pairing with \(q\) is \(\lVert u\rVert^2>0\). Thus knowledge of the observed activations identifies the first-layer output at a new query exactly when it lies in the span, provided the output space has a nonzero vector. For any bounded linear perturbation \(D\) that vanishes on \(S\), the shift satisfies \(\lVert Dq\rVert\le\lVert D\rVert\lVert q-P_Sq\rVert\).

An explicit example takes training query \(e_0\), test query \(e_1\), and fixed scalar keys \(+1,-1\). The query maps \(W(x)=x_0+x_1\) and \(W'(x)=x_0-x_1\) agree at the training query with activation \(+1\). On the test query, the normalized-dot margin for key \(+1\) changes from \(+2\) to \(-2\). Every query activation and key used to compute a normalized score in this witness is nonzero.

A scalar step preserves every linear span containing its direction. For the direction \((1,1)\), diagonal rescaling gives \((a,b)\), which stays in the original one-dimensional span exactly when \(a=b\). This is an algebraic possibility for positive unequal coordinate scales. The proof concerns exact arithmetic and equivalent or rescaled maps. Attribution of observed learned updates is an empirical question.

## Verification

Lean 4.23.0 compiles this standalone module with warnings treated as errors. The twelve-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/query_span_identifiability/check.sh "$mathlib" "$lean" "$lake"
```
