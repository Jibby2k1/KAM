# E613 · Reference score energy and singular margin certificates

E612 brackets the least residual Frobenius norm in the original ConditionalQA E5 coordinates. E613 asks how large a residual's change to signed scores is on a declared reference experiment when the scorer can be written in different coordinates. E598 and E603 establish score and local Fisher gauge identities. E613 adds the product-reference energy and its singular dual margin certificate. The earlier held-sign trust-region result handles a general observation map. The product structure here gives explicit covered directions and dual weights.

## Product reference and gauge

Draw a query column `u` and a key-contrast column `v` independently from fixed finite laws. Write `M_u = E[uuᵀ]` and `M_v = E[vvᵀ]` for their uncentered second moments. For the residual score `uᵀWv`,

```text
E_prod(W) = E[(uᵀWv)²]
          = tr(Wᵀ M_u W M_v)
          = ||M_u^(1/2) W M_v^(1/2)||_F².
```

The square root is the RMS change in raw comparison score on the specified product law. For finite rows `Q` and `K`, multiply them on the left by the diagonal square roots of the reference weights. The squared Frobenius norm of the resulting weighted score grid is exactly this energy. The trace identity is the classical bilinear form of column-stacking with the Kronecker product, which has metric matrix `M_v ⊗ M_u`. [Van Loan, *The ubiquitous Kronecker product*](https://par.cse.nsysu.edu.tw/resource/paper/2015/151020/The%20ubiquitous%20Kronecker%20product.pdf)

Change column coordinates by any invertible `A` and `B` with `u'=Au`, `v'=Bv` and `W'=A⁻ᵀWB⁻¹`. Every score, hence its product energy and its joint score moments on identically transported observations, stays equal. The moments transform by congruence. The comparison functional `C` transforms as `C'=ACBᵀ`, so its pairing with `W'` stays equal. A baseline score matrix must undergo the same transport. An identity baseline retains that coordinate representation under reciprocal gauges satisfying `AᵀB=I`.

Independence gives the two-moment formula. With both marginals uniform over `e₁,e₂` and `W` equal to the off-diagonal swap, the product energy is ½, the same-index joint energy is 0, and the opposite-index joint energy is 1. Predictive Fisher uses a deployed joint law and conditional response probabilities. For categorical output it involves within-context centered score changes under those probabilities. The product experiment supplies a different reference estimand. [Martens and Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature*](https://proceedings.mlr.press/v37/martens15.html)

## Null directions and exact dual margin bounds

Let `P_u` and `P_v` project orthogonally onto the spans of positive-probability query and contrast vectors. Every squared score has positive weight on the product of the two supports. Zero energy means zero scores on the support grid, which by bilinearity is equivalent to `P_u W P_v=0`. If those spans have dimensions `r_u,r_v`, this seminorm sees `r_u r_v` linear dimensions. An exact reconstruction map for the two row spans gives the same block criterion without a numerical rank threshold.

Write the moment eigenvalues as `a_i,b_j ≥ 0` in their orthonormal bases. The primal energy is the sum of `a_i b_j W_ij²`. The functional `⟨C,W⟩_F` has finite maximum over `E_prod(W)≤R²` precisely when `C=P_u C P_v`. In that case the maximum equals

```text
R D(C),   D(C)² = Σ_{a_i b_j>0} C_ij²/(a_i b_j).
```

Equivalently `D(C)=||M_u^(†/2) C M_v^(†/2)||_F` on the covered block. If `D(C)>0`, taking the covered `W_ij = R C_ij / (D(C) a_i b_j)` attains the maximum, and its negative attains the minimum. The zero dual gives only zero. An uncovered nonzero coordinate realizes every signed value at zero energy. For a non-spectral certificate, provide an exact verified factorization `C=Q_wᵀ H K_w`. It gives `⟨C,W⟩ = ⟨H,Q_w W K_wᵀ⟩` and upper-bounds the dual size by `||H||_F`. A rational-weight version may use unweighted design rows and the squared norm `Σ H_uv²/(p_u q_v)` on the positive-probability grid.

For signed margin rows `A_l = u_l v_lᵀ`, original margins `b_l`, and required floors `γ_l`, choose nonnegative weights `λ_l`. Put `C=Σ_l λ_l A_l` and `d=Σ_l λ_l(γ_l−b_l)`. If `C` is covered, an energy budget `R²` requires `d≤R D(C)`. When `d>0` and `D(C)>0`, this certifies `R≥d/D(C)`. If `d>0` and `D(C)=0`, the rows are infeasible at any budget. Uncovered components can cancel in the aggregate even when particular rows lack any finite dual bound. A selected witness establishes a necessary bound on the simultaneous constraints.

## Exact counterexamples

- With reference query and contrast always `e₁`, matrices `t e₂e₂ᵀ` have score energy 0 for every real `t`. A held pair `(e₂,e₂)` sees its arbitrary signed value. Adding `ε||W||_F²` changes the admitted matrix set and makes this margin bounded. A ridge defined through extra reference score experiments would have its own declared distribution.
- The residuals `e₁e₁ᵀ` and `e₂e₂ᵀ` both have Frobenius norm 1. Their reference energies above are 1 and 0. Under a query coordinate scale 128, the first residual has norm 1/128 and exactly the same score field. Original-coordinate Frobenius bounds remain useful with those coordinates and a separate query/contrast norm budget.
- Reference score energy bounds RMS. Put mass 1/65,536 on query `e₁`, put the remaining mass on `e₂`, and always use contrast `e₁`. The residual `256 e₁e₁ᵀ` has unit energy and a supported score of 256.

Lean checks the finite score-grid, weighted trace, gauge and zero-support statements, the exact row-space reconstruction criterion, the score-grid adjoint, and the spectral-coordinate bound, sharpness, uncovered case and necessary signed-margin inequality. The square-root and Kronecker expressions interpret the checked weighted trace and diagonal-coordinate formulas using the classical real symmetric spectral decomposition. The rational replay includes 96 gauge and moment reductions, 125 dual inequalities, exact dual extrema and the singular, ridge and joint counterexamples. [Proposed fit-only diagnostic](FIT_ONLY_PROSPECT.md)

## Replay

Use Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3.11
```

The command verifies source digests, compiles with warnings as errors, audits all 16 theorem dependencies and reproduces the rational receipt.
