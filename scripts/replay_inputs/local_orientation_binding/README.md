# Binding with visible local orientation anchors

Fix signed cues \(u,v\), a candidate sign \(a\), independent orientation signs \(s_q,s_k\), and unit axes \(A,B\) in two real inner-product spaces. The generated raw inputs are \(q=uA+n\) and \(k_a=avB+m_a\), with fixed nuisance vectors \(n,m_a\). The raw inputs repeat across all four orientation worlds, while the correct candidate is \(a=uvs_qs_k\).

Flipping either orientation flips the correct label. A deterministic raw-only selector that always chooses one sign gets exactly two of the four worlds correct. Revealing either one orientation still leaves two worlds with identical visible inputs and opposite labels for each exposed sign. [Lean source](LocalOrientationBinding.lean) · [General input-collision proof](../../../docs/research/EvidenceCollision.lean)

With visible anchors \(s_qA,s_kB\), the product of local observed inner products is

\[
\langle q,s_qA\rangle\langle k_a,s_kB\rangle
= (us_q)(avs_k)
= auvs_qs_k,
\]

provided the nuisances are orthogonal to their respective unit axes. The score is exactly \(+1\) for the correct candidate and \(-1\) for the other. Independent linear isometries on the query and key sides preserve these inner products when each map is applied to both the raw input and its anchor on that side. The sides can map into different codomains.

The certificate applies to the fixed generated observation and nuisance structure. Learning the anchors, approximate orthogonality, and transfer to natural inputs are separate empirical questions. [Cue-placement companion](../key_norm_binding/README.md)

## Verification

Lean 4.23.0 compiled both pinned modules with warnings treated as errors. All twelve audited theorems use only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/local_orientation_binding/check.sh "$mathlib" "$lean" "$lake"
```
