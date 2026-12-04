# Did the held rotations point the wrong way or move too far?

The archived own-arm rotations increased late held profile error in every fixed cell. The published error says whether the full correction helped. It leaves open whether the correction failed to point toward the identity residual or had a positive projection whose direction could only support a smaller move. This is a fixed geometric decomposition of the archived result. Freeze the present code and scope before opening the decomposition. [Original held coordinate alignment](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/profile_coordinate_alignment/RESULT.md)

## Exact replay and paired comparisons

Authenticate the public receipt at SHA-256 `3b26ad8dd104b6989779e3156ab8304e325d50c87879c467c830f8852a323493` and the original owner alignment stage and source manifests. Load only the same two sealed profile projections with the original loader. Require the original 138 HotpotQA and 148 unlinked 2Wiki families, paired folds, 32 rank coordinates, three fixed fits, two query maps, and four saved checkpoint ages. Reproduce all 72 cells of the original safe alignment aggregate byte for byte with the original implementation and complete correspondence reference. An exact replay failure stops before the new calculation.

Measure only update 192→256. Compare the own and opposite-arm maps for the same recipient rows, fitted-fold means and original positive distance scale. Take \(10^{-8}\sigma_1\) as the nominal retained-rank cutoff and preserve \(10^{-9}\sigma_1\) and \(10^{-7}\sigma_1\) as the same sensitivity comparisons. Preserve unresolved maps, zero identified rank and undefined relative error when the identity SSE is zero. The output may contain 12 cells per source and their three registered ranks. It contains aggregate cell measures and source/arm pairing only. [Original alignment protocol](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/profile_coordinate_alignment/PROSPECT.md)

## Error terms and decision labels

Let \(x\) be the represented centered scaled identity prediction, \(y\) the represented centered later profile, and \(p\) the represented original aligned prediction \(xQ\). Lift these three binary64 arrays to exact dyadic rationals before computing \(r=y-x\) or \(d=p-x\). Accumulate
\[
 R=\langle r,d\rangle_F,\qquad D=\|d\|_F^2,\qquad
 E=\|y-x\|_F^2,\qquad E_Q=\|y-p\|_F^2.
\]
For every cell verify exactly that \(E-E_Q=2R-D=2\langle y,d\rangle_F-(\|p\|_F^2-\|x\|_F^2)\). Preserve the last norm difference because a represented matrix product has its own rounding error even when the fitted map is close to orthogonal.

The primary new outcome is the count of the 24 original nominal own cells in each prespecified branch.

- \(D=0\). Zero represented move and zero gain.
- \(D>0,\ R\le0\). Nonpositive signed alignment incurs a positive move cost.
- \(0<2R<D\). A positive local direction loses at full magnitude. The frozen chord would improve this same paired squared error at sufficiently small positive scale.
- \(D>0,\ 2R\ge D\). Exact break-even or improvement. Report those two cases separately.

Report the branch under both established sensitivity cutoffs and for the opposite-arm map. Keep the own-minus-opposite relative gain paired within recipient and cutoff. Include exact sums, the dimensionless cancellation condition \((2|R|+D)/|2R-D|\) when the gain is nonzero, and per-cell counts of the same four directions across its individual families. Families, folds, fits and cutoffs are repeated descriptions of the archived populations. No new significance test, cutoff choice, damping fit or checkpoint intervention follows from those counts. Signed alignment could be called positive on the archive with small local dose, while a predictive or causal claim needs its own held outcome test.

## Arithmetic and custody

Original held RMS and relative error must replay at each map and cutoff. For each of the two old rounded MSEs, compare its reconstructed SSE from the represented average to the exact dyadic SSE using an absolute arithmetic budget. With \(n\) scalar coordinates, \(u=2^{-52}\) and minimum positive subnormal \(\eta=2^{-1074}\), the conservative budget is \(16(n+4)uE+16(n+1)\eta\) for its corresponding exact SSE \(E\) and \(0<n<2^{20}\). Subtraction of represented binary64 inputs is relatively bounded for normal results and exact if the result is subnormal. Squaring contributes at most \(4u\) relative plus one subnormal unit to the already rounded difference, relative to its exact square. Every reduction term is nonnegative. Summing it contributes at most \(2nu\) relative plus accumulated underflow allowances, and then division by the exactly represented count adds at most one ulp. The larger budget covers their composition and additive term. This model assumes ordinary IEEE binary64 arithmetic in the original CPU reduction. The represented matrix multiply is upstream of the exact inputs to this calculation.

The difference of the two reproduced rounded SSEs must lie within the sum of their budgets around the exact gain. Record whether that interval certifies its sign. Use the exact dyadic terms for all branch decisions, keeping equality as a separate state. These checks separate the sign of a represented result from unobserved ideal-arithmetic changes to a numerical SVD.

Run a fresh owner-only CPU stage with the original numerical environment, one BLAS thread, the old stage intact, the independently pinned prospect and three new source manifest members. Publish only these finite cell summaries and original/prospect commitments. Do not read answer arrays or write raw profile rows, per-family residuals, covariance factors or rotations. Generated tests cover all four branches, near-cancellation and subnormals, and paired map/cutoff replay.
