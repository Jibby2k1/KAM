# Formal verification of KAM policies

The Lean results describe the exact mathematical specifications used to reason about KAM. Each result records its assumptions so that empirical claims can be checked against the correct reference.

| Scope | What Lean checks |
| --- | --- |
| Binding expressivity | On an additive four-view fixture with two fixed keys, the affine ranker can satisfy at most three strict bindings, and this ceiling is attained. One interaction product satisfies all four. [Binding proof](EvidenceBinding.lean) |
| Bias-free SiLU binding | Four SiLU units and a linear readout realize the sign of \(xy\) for every real pair \((x,y)\). The same construction covers all changes in cue magnitude on these additive coordinates. [Bias-free SiLU proof](SiLUBinding.lean) |
| Interaction projection | The signed four-view contrast removes additive single-cue terms and preserves the bilinear interaction. It can be compiled into one wider hidden layer without the output bias. [Projection proof](SiLUBinding.lean) · [Measured synthetic transfer](SILU_MAGNITUDE_TRANSFER.md) |
| Signed A/B evidence loss | An incorrect or tied mirrored choice incurs a mean cross-entropy of at least \(\log 2\). The bound is sharp and sums to a bound on the number of errors on a finite panel. [Evidence loss proof](EvidenceLoss.lean) |
| Representation | A deterministic readout cannot fulfill two opposite evidence bindings when the retained representations coincide in both mirrored presentations. [Retained-state collision](EvidenceLoss.lean) |
| Read depth | A fixed partial mask containing the first address cannot solve every two-hop payload lookup. Two memory tables can give identical values at the visible addresses and disagree at the second address. This address-only result assumes the fixed mask cannot depend on hidden payloads. [Read-depth proof](RoutingDepth.lean) |
| Hard selection | An exact top-\(k\) set maximizes the mass of fixed logits among equally sized masks. It keeps its ordering when the score gap exceeds twice the per-score error bound. Uniform proxy-weight error \(\epsilon\) bounds the lost retained weight by \(2k\epsilon\). A top-one read through a fixed address-to-output map can distinguish at most as many inputs as there are addresses. [Hard retrieval proofs](HardRead.lean) |
| Direct route supervision | If \(k\) distinct keys match or outrank a gold key under normalized probabilities, the gold probability is at most \(1/(k+1)\), so singleton gold cross-entropy is at least \(\log(k+1)\). [Ranked-gold loss bound](HardRead.lean) |
| Transfer at a given margin | A paired source margin larger than the sum of the two certified perturbation radii stays positive in the target format. The radii are premises of the result. [Margin stability](EvidenceLoss.lean) |
| Scalar optimization | Logistic loss on a directly optimized margin has derivative \(-1/(1+e^m)\). Exact constant-step gradient descent exceeds any finite margin in this scalar model. [Scalar derivative and trajectory](EvidenceLoss.lean) |
| Protected shortlist | The reference keeps the current, preceding, and first blocks. The token mask reads only positions at or before the query. It reads at most block width times the number of selected blocks, at most 512 keys for eight blocks of width 64. Complete support reproduces the dense causal mask. [Causal routing proof](ProtectedShortlist.lean) |
| Online softmax | Moving the pivot scales the exact denominator and value numerator by the same factor. Appending a disjoint block adds its newly scaled terms. A finite nonempty row has a positive denominator, and its normalized result is independent of the pivot. [Accumulator proof](ProtectedShortlist.lean) |
| Approximation error | At fixed query, key and value states, dense minus retained output equals the omitted weighted deviations from the retained output. Its norm is at most the omitted mass times a bound on the omitted deviation. Separate results bound normalization and coefficient drift, and a layerwise recurrence composes local error bounds. [Vector error proofs](ProtectedShortlist.lean) |
| Coarse block certificates | A mean-key proxy recovers the mean logit in real arithmetic. A verified range of logits bounds exponential mass, and an upper bound on omitted mass and a lower bound on retained mass certify a retained fraction. [Block mass proofs](BlockMassCertificate.lean) · [Measured certificate coverage](PRETRAINED_MASS_CERTIFICATE.md) |

The shortlist mask and accumulation theorems model the operations in the Triton route and prefill functions. Their assumptions include finite sets of valid keys and exact real arithmetic. HPG tests cover floating-point agreement on specific inputs and shapes. A whole-model numerical guarantee would require bounds for the actual precision, state propagation and classifier margins. The scalar optimization result concerns the isolated logistic objective. KAM's adapter training jointly updates shared parameters under AdamW and is evaluated empirically. [Triton implementation](../../scripts/kam_backbone_block_attention.py) · [HPG parity and quality evidence](BACKBONE_BLOCK_ATTENTION.md)

For the bias-free SiLU construction, define \(\psi(t)=\operatorname{SiLU}(t)+\operatorname{SiLU}(-t)\). Lean verifies that \(\psi\) is even and strictly increasing on nonnegative inputs, then compares \(\psi(x+y)\) and \(\psi(x-y)\). Their difference has the sign of \(xy\) because \((x+y)^2-(x-y)^2=4xy\). This gives an explicit capacity result for the two-coordinate representation. Testing whether a learned text encoder supplies comparable coordinates requires natural evaluation.

## Reproduce

The compiler checks use Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. Fetch the dependency cache from the pinned Mathlib checkout and pass that checkout to the KAM audit script.

```sh
lake exe cache get Mathlib.Analysis.SpecialFunctions.Log.Deriv Mathlib.Analysis.Normed.Module.Basic Mathlib.Algebra.Module.BigOperators Mathlib.Data.Finset.Prod Mathlib.Tactic.Positivity
bash "$KAM_REPO/scripts/check_kam_lean.sh" "$PWD"
```

The compiler records include source hashes and the axioms reported for each of the 67 public theorems. [Binding audit](../../results/nonlinear_qk_evidence_binding/lean-verification.txt) · [SiLU audit](../../results/general_benchmarks_evidence_loss/silu-lean-verification.txt) · [Evidence loss audit](../../results/general_benchmarks_evidence_loss/lean-verification.txt) · [Hard retrieval audit](../../results/general_benchmarks_evidence_loss/hard-read-lean-verification.txt) · [Read-depth audit](../../results/general_benchmarks_evidence_loss/routing-depth-lean-verification.txt) · [Protected shortlist audit](../../results/general_benchmarks_evidence_loss/protected-shortlist-lean-verification.txt) · [Block mass audit](../../results/general_benchmarks_evidence_loss/block-mass-lean-verification.txt)
