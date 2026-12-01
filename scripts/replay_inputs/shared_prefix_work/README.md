# Shared-prefix work and break-even

Let \(B\ge1\) requests share a prefix of \(P\) tokens and have suffix widths \(s_1,\ldots,s_B\), with total width \(T=\sum_i s_i\). Count logical causal query–key pairs per head and layer, including self-attention on the current token, and write \(C(n)=n(n+1)/2\). A shared prefix evaluates \(C(P)+PT+\sum_i C(s_i)\) pairs. Independent prefills evaluate \((B-1)C(P)\) additional pairs. Tokenwise operations visit \(P+T\) token positions with reuse and \(BP+T\) without, for a saving of \((B-1)P\). This extends the existing logical pair and padding accounting. [Existing count proof](../../../docs/research/RoutingWork.lean) · [Lean extension](SharedPrefixWork.lean)

For fixed pair weight \(\alpha\ge0\), token weight \(\beta>0\), and additional fixed reuse overhead \(H\ge0\), reuse wins strictly when
\[
H < (B-1)\bigl(\alpha C(P)+\beta P\bigr).
\]
The right side increases by \((B-1)(\alpha(P+1)+\beta)\) at the next prefix token. For \(B\ge2\), Lean proves that the unique first winning integer width \(P_*\) exists and satisfies \(G(P_*-1)\le H<G(P_*)\), with \(G\) the right side and a strict gain at every \(P\ge P_*\). The threshold is independent of ragged suffix widths under these fixed costs and identical unpadded suffix work. A one-request group saves zero prefix work. Physical padding, copies, kernels, and launch costs may affect measured latency and memory.

The logical cache proof considers immutable initial prefix elements, already computed ordered continuation chunks, and spare tail capacity. Repeated writes at the active end give the same active sequence as a single concatenation with the flattened chunks. When the chunks fit the spare capacity, the remaining unused tail contains the old spare suffix and the total capacity stays fixed. This applies per branch to keys and values if input values, token order, positions, and masks are held fixed. Numerical parity and hardware allocation for tensor implementations require their own measurements.

## Verification

Lean 4.23.0 compiles both modules with warnings treated as errors. The sixteen-theorem audit of the extension uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/shared_prefix_work/check.sh "$mathlib" "$lean" "$lake"
```
