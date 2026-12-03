# How much can an affine score reproduce at the same dose?

This label-free diagnostic uses the 64 existing TinyStories validation inputs, each with the same six frozen decoders. The original non-affine residual provides a target first-order post-OV write. For each view, compare the original affine direction with a newly fitted same-key affine direction whose stock-probability weighted score RMS is at most one. Apply both affine directions and the residual at the same coefficient through the ordinary native suffix.

## Tangent geometry

Write \(Q\) for the weighted-orthonormal affine chart, \(B\) for its map into the post-OV write tangent and \(t\) for the residual tangent. Minimize \(\|Ba-t\|_2\) over \(\|a\|_2\le1\). A feasible candidate gives an upper bound. For each unit-ball witness \(u\), a lower bound is \(u^\mathsf Tt-\|B^\mathsf Tu\|_2\). The exact represented brackets span at most \(1.88\times10^{-16}\) in absolute L2 error.

All 384 views are charted with nontrivial tangents. **106/384** have a certified affine candidate within 5% relative error. **143/384** have a lower bound greater than 10%, and the other **135/384** fall in the unresolved band. The unrestricted retained-span residual is at most \(1.54\times10^{-12}\) across this roster. The measured tangent obstruction in those 143 views is a score-budget restriction. Removing it in the tangent model does not set the size of finite write or logit error.

## Ordinary-native physical comparison

A joint match requires both the post-OV write error and centered terminal logit RMS error to be at most 10% of the respective nontrivial residual-to-stock distances. All three physical arms complete every view.

| Residual coefficient | Affine tangent fit, joint matches | Original affine direction, joint matches |
| --- | ---: | ---: |
| −1/4 | 2/384 | 0/384 |
| −1/16 | 64/384 | 0/384 |
| +1/16 | 83/384 | 0/384 |
| +1/4 | 9/384 | 0/384 |
| Original adaptation coefficient | 3/384 | 0/384 |

At the original coefficient, the paired improvement is **+0.781 [0.000, 1.823] percentage points**. The fit matches the write alone in 3 views and centered logits alone in 21. The same suffix is used in every comparison. The finite result on the tested directions motivates fitting the finite write directly at the same score budget. A failure of the tangent construction does not prove the finite write unattainable.

An exact four-slot counterexample establishes why even perfect tangent matching can miss. Two centered orthogonal directions have the same nonzero derivative and equal RMS, while their finite writes differ at every nonzero common dose. [Lean counterexample and trust-ball proof](formal/README.md)

Joel RTX PRO 6000 job **53987802** completed after its owner directory mode was corrected. The earlier launcher **53987420** stopped before opening inputs. Stock and edited operations were bitwise repeatable on the separate six-model generated admission. No next-byte target or E716 held input was opened. These validation inputs are reused diagnostics. [Prospective evaluation](PROSPECTIVE_E729.md) · [Pooled measurement](assessment.safe.json)
