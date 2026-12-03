# E628 audit of joint reference energy and rank

The original `JointReferenceRank.lean` proves a valid rank-one upper bound and gives a diagonal full-rank witness at the same unnormalized joint energy. The proof counts all `n²` coordinates when bounding the off-diagonal sum. This audit uses `n(n−1)`, gives the exact unconstrained optimum, and extends the rank estimate to an orthonormal factorization of any width.

## Exact statements

Take `n≥1`, `L>1`, `m=n(n−1)`, target `M(W)=Σᵢⱼ Wᵢⱼ` and unnormalized energy `E(W)=Σᵢ Wᵢᵢ²+L Σᵢ≠ⱼ Wᵢⱼ²`. Define `D=I+(J−I)/L`, where `J` is all ones, and `S=n+m/L`. The weighted inner product with `D` equals `M`; `E(D)=S`. Completing the square gives

`E(tD−bW) = t²S−2tb M(W)+b²E(W)`.

The exact maximum of `M` over `E≤1` is `√S`, attained uniquely at `D/√S`. Equality follows from the displayed identity and positive definiteness. For `L>1`, `D=(1−1/L)I+J/L` has eigenvalues `1+(n−1)/L` in the all-ones direction and `c=1−1/L` in its orthogonal complement. Its rank is `n`.

For `1≤r≤n`, write a rank-at-most-`r` matrix as `U R` with `UᵀU=Iᵣ`, extending its column space by orthonormal directions if needed. Scalar Cauchy–Schwarz gives `tr(W)²≤r||W||²_F`; also `offsum(W)²≤m·offsq(W)`. Apply Cauchy–Schwarz to the two nonnegative coordinates `|tr(W)|/√r` and `√((L−1)·offsq(W))` to obtain

`M(W)² ≤ [r+m/(L−1)] E(W)`.

A complementary bound is strict for every `L>1` and `r<n`. If `E(W)>0`, choose `t=M(W)/E(W)`. Then `E(D−tW)=S−M(W)²/E(W)`. Take `n−r` orthonormal vectors in `ker W` and complete to an orthonormal basis. The squared Frobenius norm of `D−tW` includes at least `(n−r)c²`, since `||Dv||≥c||v||`. Hence

`M(W)² ≤ [S−(n−r)(1−1/L)²] E(W)`.

The smaller of the two ceilings is valid. A diagonal matrix supported on `r` entries attains squared efficiency `r`; the first ceiling converges to `r` as `L` increases without bound. Rank zero gives zero. The exact finite-`L` constrained optimum is left open. Lean checks the ray-square identity, the exact unconstrained upper and attainment, the rank estimate from orthonormal factors and the transfer from an arbitrary certified tail floor. The orthonormal kernel argument for the explicit Frobenius tail floor and the unrestricted equality characterization are given above on paper.

## Candidate-bank construction

Use five coordinates. For each of the 16 index pairs `(i,j)` on the first four coordinates make one generated two-query component when `i=j` and 257 otherwise. Every component has query occurrences `±eᵢ` and one common two-key inventory `k±=±(3/5)eⱼ+(4/5)e₅` of exact unit keys. With both orders of the distinct key pair sampled equally, the signed contrasts are `±(6/5)eⱼ`. The resulting joint reference gives positive probability to all 64 signed dyads. The global query and contrast marginals are exactly uniform over their eight respective signed atoms. The product reference crosses those same two marginals independently.

Let `Z=n+n(n−1)L`, `α=6/5`, and use raw stock-plus-residual score `qᵀ(I+W)k`, with the residual supported on the first four coordinates. The generated fixture subtracts the stock gap from every ordered raw score pair, verifying the actual residual `qᵀW(k⁺−k⁻)`. Joint residual score energy is `α²E(W)/Z`; independent energy is `α²||W||²_F/n²`. A held query `a=(1,1,1,1,0)/2` with keys constructed in its direction has held residual gap `αM(W)/n` and stock gap `α`. Thus the squared held residual gap divided by physical reference energy has unrestricted joint maximum `ZS/n²`; the same statistic under the product law has maximum `n²`, attained with rank one. Rank penalties compare each rank budget with the unrestricted optimum for its own reference.

At `n=4,L=257` the fixture has 3,088 generated component occurrences and 6,176 endpoint occurrences. In unnormalized units the exact unrestricted joint squared efficiency is `1040/257`. The improved rank-one ceiling is `67/64`, and the rank-one diagonal witness achieves `1`. In physical units the joint unrestricted squared efficiency is `200720/257`, versus product `16`. The receipt also checks raw score arithmetic, energy and held gap for the all-ones residual, each of the four diagonal-rank witnesses, and `D`, plus 440 rational asymmetric factor cases.

A separate literal held ordering uses the same unit query and keys, with stock score `−(3/8) qᵀk`. At unnormalized joint budget `E≤1` the stock gap is `−9/20`, and tying requires `M≥3/2`. Rank at most two has squared ceiling `131/64 < (3/2)²`, so it cannot tie or reverse the held ordering. The full-rank witness `W=I/2` spends exactly one and reaches raw margin `+3/20`. This is a fixed-stock constructed sign transfer under one energy cap.

This construction varies which bank occurs with each query family. A globally identical candidate bank sampled by exactly the same rule conditional on each query gives the product law. If every pairwise contrast in one bank must be a pure basis direction, the distinct keys must share a line parallel to one basis direction. Two nonzero differences from a base key on different axes would give a mixed-axis difference with each other. A line intersects the unit sphere in at most two points, so a larger bank with distinct unit keys and all ordered pairs counted necessarily adds other contrasts. Wider banks with a prespecified eligible-pair sampling rule are possible, and changing the rule changes the reference. The generated occurrence vectors deliberately repeat, including across component IDs. The fixture establishes possibility for exact continuous embeddings and the declared weighting, with no measurement of native corpus composition, independent text families, or top-k retrieval quality.

## Replay

Use a built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0, and Python 3.11 or later.

```sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

The replay verifies source and receipt hashes, compiles the original and audit sources with warnings as errors, audits all 23 declarations, and regenerates the exact rational receipt. The original source copy has SHA-256 `d540c1a760628b7ee9792ff6cb52825a1f9d11de28ac36263d90308c1b38028c`.
