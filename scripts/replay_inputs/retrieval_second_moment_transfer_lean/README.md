# Fixed quadratic retrieval gains under second-moment shift

Fix two ridge designs before evaluating the populations. Let `D = P_B − P_A` be their residual contrast in a common real feature space and let `g(x) = xᵀDx`. For reference and audit weighted averages, define their uncentered second-moment difference `Δ = E_ref[xxᵀ] − E_audit[yyᵀ]`. The exact change in mean gain is

\[
\delta=E_{\rm ref}g-E_{\rm audit}g=\operatorname{tr}(D\Delta).
\]

Equal uncentered second moments give zero shift for every fixed design contrast. This holds even when every cross-population point distance is large. The result complements the E546 coupling bound. The mean and centered covariance individually omit information needed for the identity. Uncentered second moments contain their combined contribution. [E546 finite coupling bound](../retrieval_coverage_stability_lean/README.md)

## Exact geometry and sharp enclosure

Write the real symmetric moment difference as `Δ = U diag(λ) Uᵀ` in orthonormal coordinates, and let `d_i = (UᵀDU)_{ii}`. The shift is the exact signed dot product `Σ λ_i d_i`. If the design energies are in `[a,b]`, its sharp upper endpoint assigns `b` to positive moment eigenvalues and `a` to negative ones. The lower endpoint reverses these assignments. An orthogonal design diagonal realizes both endpoints over the stated matrix class. A ridge design constrained to a specific observation inventory need not attain either endpoint. Equivalently,

\[
\left|\delta-\frac{a+b}{2}\operatorname{tr}\Delta\right|
\le \frac{b-a}{2}\|\Delta\|_*,
\qquad \|\Delta\|_* = \sum_i |\lambda_i|.
\]

This bound uses the trace norm of a real symmetric moment difference. The trace is the difference of weighted mean squared feature lengths. It is zero for normalized unit rosters, and equal average energy suffices. A single anchor-to-arm ridge gain admits `[0,1]`. A contrast between two arms admits `[-1,1]`. Measured or separately certified tighter common endpoints can replace these bounds. E545 keeps `P₀x⊗y` at its projected norm. Its trace can be nonzero, so an asymmetric enclosure such as `[0,1]` must retain the trace term. [E545 source protocol](../mashqa_reference_target_geometry/PROSPECTIVE_E545.md)

## Low-rank cancellation

If the design contrast factors as `D = V diag(η) Vᵀ` with `r` columns, Lean proves `rank(D) ≤ r` and

\[
\delta = \sum_{i=1}^r \eta_i\bigl(E_{\rm ref}(v_i^\top x)^2-E_{\rm audit}(v_i^\top y)^2\bigr).
\]

The columns may be rectangular and nonorthogonal. Agreement of those individual second energies on every nonzero signed mode suffices for zero shift. Signed weighted terms may also cancel in total. The sum of their absolute values gives a second independent upper bound. Off-diagonal disagreements invisible to these modes do not matter. The exact fixture has a substantial off-diagonal moment difference, a design with zero shift, and orthogonal projections with opposite shifts of magnitude `24/25`. It also has two fixed ridge arms whose scalar gains change by `8/5`, with one signed direction from each arm.

The earlier rank-one ridge update gives a factorization for each new observation relative to a shared anchor. Adding `s` rows to each arm gives at most `2s` signed columns for their residual difference. For E545's two selected 261-row arms that is at most 522 columns before compression. The rank bound concerns the gain operator in the original feature coordinates. [Rank-one information update](../retrieval_bridge_information_lean/README.md)

## In-place aggregate diagnostic

A data custodian can keep both rosters and all directions local. The smallest release for an already evaluated fixed contrast is the overall measured reference gain, the signed uncentered moment contraction, and a validated rounding/error margin. For a decision bound that does not expose modes, release the measured trace shift, a validated upper bound on its nuclear norm, and the design's `[a,b]`. For a design-specific bound, release the sum of absolute weighted mode-energy shifts only. The low-rank bound can be smaller when unrelated moment modes move. For the two 128-case empirical E545 populations, the nonzero moment spectrum can be computed in their span of dimension at most 256. A local orthogonal compression of their weighted features gets that spectrum from a matrix of size at most 256. An E545 projected-lift Gram can form this compression without constructing the ambient Kronecker feature array. A certified upper bound also follows without an eigensolve. Write the uncentered moment difference as `Z diag(γ) Zᵀ`, where the signed weights `γ` combine both rosters and the columns of `Z` are their feature vectors. The compact Gram `G=ZᵀZ` gives `tr(Δ²)=Σᵢⱼγ_iγ_j G_ij²` exactly. The bound `‖Δ‖_*² ≤ r tr(Δ²)` holds with `r` any certified upper bound on its spectral support size, including the total number of columns. Squaring a nonnegative proposed upper bound permits an exact rational check when the compact Gram is exact. Certified intervals with floating Gram inputs need outward rounding and a separate numerical error budget. An ordinary floating eigensolve alone supplies an estimate.

With shift interval `[l,u]`, the corresponding empirical audit gain is in `[reference gain − u, reference gain − l]`. Compare that interval directly with the preregistered `.02` threshold. A reference-only estimate with an unknown audit moment gives no such certificate. These identities refer to the fixed operator and disclosed empirical populations, and carry no sampling or unseen-label guarantee. The release can exclude all row coordinates, individual moments, eigenvectors, roster IDs, and matching pairs. Any actual disclosure remains with its data custodian.

## Replay

Use Lean 4.23.0, the built Mathlib checkout `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3.11
```

The axiom audit checks all named Lean theorems with warnings treated as errors. The independent exact rational replay covers 50,625 spectrum/design combinations and endpoint attainment for 625 signed spectra. The fixture includes equal moments with all pair distances at least `6/5`, opposite extreme design alignments, low-rank ridge contrasts, and the unequal-energy trace correction. It also checks 27 compact signed-Gram trace squares directly against ambient products.
