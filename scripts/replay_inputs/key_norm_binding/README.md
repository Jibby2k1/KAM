# Fixed-query binding through key norms

The generated quartet has two cues \(u,v\in\{-1,+1\}\) and two candidate signs \(a\in\{-1,+1\}\). A correct ranking strictly prefers \(a=uv\).

For a fixed query \(q\), consider the key family \(k_a(u,v)=o_a(v)+u d\), with the same cue direction \(d\) for both candidates. The raw dot-score margin is \(q\cdot(o_+(v)-o_-(v))\). Its value depends only on \(v\), so each fixed \(v\) allows at most one strict win across the two \(u\) values. A constant candidate choice attains the ceiling of two wins. [Lean source](KeyNormBinding.lean)

A fixed unit query \((1,0)\) and keys \((1,u-av)\) yield these exact comparisons.

| Scoring rule | Correct candidate | Other candidate |
| --- | ---: | ---: |
| Raw dot, fixed query and shared key slope | 1 | 1 |
| Cosine, same fixed query and keys | 1 | \(1/\sqrt{5}\) |
| Raw dot, split query and keys | 1 | −1 |

Each key map is affine in \((u,v)\) for its fixed candidate sign. Cosine divides its raw score by \(\sqrt{1+(u-av)^2}\), which supplies the candidate-dependent comparison. When both keys have the same positive norm, cosine with a nonzero query preserves raw ranking exactly. For the split construction, take query \((u,0)\) and key \((av,0)\).

The results concern this fixed two-candidate representation and exact scores. The split construction places a cue on each side, and the key-only construction assumes the same \(u\) direction for both keys. The separate evidence-binding proof concerns affine scoring on additive features with fixed keys and has its own three-of-four ceiling. [Additive evidence-binding proof](../../../docs/research/EvidenceBinding.lean)

## Verification

Lean 4.23.0 and pinned Mathlib compiled all thirteen theorems with warnings as errors. The report lists only the standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/key_norm_binding/check.sh "$mathlib" "$lean" "$lake"
```
