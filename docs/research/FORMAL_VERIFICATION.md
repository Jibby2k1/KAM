# Formal verification of KAM policies

The Lean results describe the exact mathematical specifications used to reason about KAM. Each result records its assumptions so that empirical claims can be checked against the correct reference.

| Scope | What Lean checks |
| --- | --- |
| Binding expressivity | On an additive four-view fixture with two fixed keys, the affine ranker can satisfy at most three strict bindings, and this ceiling is attained. One interaction product satisfies all four. [Binding proof](EvidenceBinding.lean) |
| Signed A/B evidence loss | An incorrect or tied mirrored choice incurs a mean cross-entropy of at least \(\log 2\). The bound is sharp and sums to a bound on the number of errors on a finite panel. [Evidence loss proof](EvidenceLoss.lean) |
| Representation | A deterministic readout cannot fulfill two opposite evidence bindings when the retained representations coincide in both mirrored presentations. [Retained-state collision](EvidenceLoss.lean) |
| Hard selection | An exact top-\(k\) set maximizes the mass of fixed logits among equally sized masks. It keeps its ordering when the selected-versus-omitted score gap exceeds twice the per-score error bound. A top-one read through a fixed address-to-output map can distinguish at most as many inputs as there are addresses. [Hard retrieval proofs](HardRead.lean) |
| Transfer at a given margin | A paired source margin larger than the sum of the two certified perturbation radii stays positive in the target format. The radii are premises of the result. [Margin stability](EvidenceLoss.lean) |
| Scalar optimization | Logistic loss on a directly optimized margin has derivative \(-1/(1+e^m)\). Exact constant-step gradient descent exceeds any finite margin in this scalar model. [Scalar derivative and trajectory](EvidenceLoss.lean) |
| Protected shortlist | The reference keeps the current, preceding, and first blocks. The token mask reads only positions at or before the query. It reads at most block width times the number of selected blocks, at most 512 keys for eight blocks of width 64. Complete support reproduces the dense causal mask. [Causal routing proof](ProtectedShortlist.lean) |
| Online softmax | Moving the pivot scales the exact denominator and value numerator by the same factor. Appending a disjoint block adds its newly scaled terms. These are the real-arithmetic updates implemented by the protected prefill reference. [Accumulator proof](ProtectedShortlist.lean) |
| Approximation error | At fixed query, key and value states, dense minus retained output equals the omitted weighted deviations from the retained output. Its norm is at most the omitted mass times a bound on the omitted deviation. A separate result bounds normalized coefficient drift, and a layerwise recurrence composes local error bounds. [Vector error proofs](ProtectedShortlist.lean) |

The shortlist mask and accumulation theorems model the operations in the Triton route and prefill functions. Their assumptions include finite sets of valid keys and exact real arithmetic. HPG tests cover floating-point agreement on specific inputs and shapes. A whole-model numerical guarantee would require bounds for the actual precision, state propagation and classifier margins. The scalar optimization result concerns the isolated logistic objective. KAM's adapter training jointly updates shared parameters under AdamW and is evaluated empirically. [Triton implementation](../../scripts/kam_backbone_block_attention.py) · [HPG parity and quality evidence](BACKBONE_BLOCK_ATTENTION.md)

## Reproduce

The compiler checks use Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. Run the following from the pinned Mathlib checkout, with `KAM_REPO` set to the KAM checkout's absolute path.

```sh
lake exe cache get Mathlib.Analysis.SpecialFunctions.Log.Deriv Mathlib.Analysis.Normed.Module.Basic Mathlib.Algebra.Module.BigOperators Mathlib.Data.Finset.Prod Mathlib.Tactic.Positivity
for proof in EvidenceBinding EvidenceLoss HardRead ProtectedShortlist; do
  lake env lean -DwarningAsError=true --root="$KAM_REPO/docs/research" "$KAM_REPO/docs/research/$proof.lean"
done
```

The compiler records include source hashes and the axioms reported for each of the 37 public theorems. [Binding audit](../../results/nonlinear_qk_evidence_binding/lean-verification.txt) · [Evidence loss audit](../../results/general_benchmarks_evidence_loss/lean-verification.txt) · [Hard retrieval audit](../../results/general_benchmarks_evidence_loss/hard-read-lean-verification.txt) · [Protected shortlist audit](../../results/general_benchmarks_evidence_loss/protected-shortlist-lean-verification.txt)
