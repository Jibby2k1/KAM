# E593 — A norm–margin certificate for retrieval residual rank

For each fixed signed comparison let the query be q_j and let d_j = k_j⁺ − k_j⁻ denote the oriented key difference. A fixed backbone contributes baseline b_j. A shared residual W must satisfy

```text
b_j + q_jᵀ W d_j ≥ γ_j .
```

Take any nonnegative witness weights a_j, with or without normalization. Let

```text
S = Σ_j a_j (γ_j − b_j)
C = Σ_j a_j q_j d_jᵀ .
```

If rank(W) ≤ r and ‖W‖_F ≤ B, the necessary condition is

```text
S ≤ B √(Σ_{i=1}^r σ_i(C)²) ≤ B √r ‖C‖op .
```

The sum is over the r largest singular values, padding with zeros as needed. If the same γ applies to every comparison and the weights sum to one, S is γ minus the weighted baseline. A strict violation excludes **every** residual in the specified rank and norm class. To infer minimum required rank when a feasible residual exists, increase r until the upper bound can reach S. A rank-16 truncation miss by itself supplies no such lower bound. The certificate applies only to the specified fixed score decomposition, weighted constraints and norm budget.

## Checkable form

The lower bound S ≤ ⟨W,C⟩_F follows from a nonnegative weighted sum. Factor W = Σ_i s_i u_i v_iᵀ with orthonormal frames. The Frobenius norm squared is Σ_i s_i². Cauchy–Schwarz first bounds the pairing by ‖W‖_F √(Σ_i ‖Cv_i‖²). A checkable Gram inequality

```text
CᵀC ≼ τI + Σ_l p_l p_lᵀ,  τ ≥ 0
```

bounds the captured energy by rτ + Σ_l‖p_l‖² by Bessel. One can check PSD slack by exact factorization independently of the retrieval optimizer. The empty correction with τ = M² gives the cheap operator-cap bound if M ≥ ‖C‖op. With positive S, an exact rational rejection check is S² > B²(rτ + Σ_l‖p_l‖²). An approximate spectrum alone supplies no certification.

For a supplied exact orthogonal spectral expansion of CᵀC, let p_l = √max(σ_l² − τ, 0) v_l. Any τ between the r-th and (r+1)-th energies gives rτ + Σ_l‖p_l‖² = Σ_{i≤r} σ_i², including tied thresholds. At r=0 choose τ at least the largest energy, and at full width choose τ=0. A weighted pairing attains the sharp bound at a positively scaled top-r truncation of C with norm B, or trivially when the capped singular energy vanishes. This attainment concerns the support function of the rank-and-norm class. Individual constraints still have to hold for the same W. The spectral step is classical low-rank trace geometry, with the Ky Fan maximum principle applied to CᵀC. [Fan 1949](https://doi.org/10.1073/pnas.35.11.652) · [Fan 1951](https://doi.org/10.1073/pnas.37.11.760)

## What the witnesses distinguish

- Two signed coordinate constraints W₁₁,W₂₂ ≥ 1 give C = I/2 with equal weights. At B = 3/2 the rank-one ceiling is 3/4 and the requirement is 1. W = I fits under the budget. The rank-one all-ones matrix fits the same margins when B = 2, attaining the weighted rank-one bound there. The hypothesis concerns a registered positive margin and finite norm. More generally a zero witness C with positive S rules out every W, regardless of budget.
- For C = diag(3,1,0) and r = 2, a rational Gram witness gives energy 10 versus the operator-cap energy 18. W = C attains the top-energy weighted pairing. Removing one of the supplied correction factors fails the exact PSD check.
- Add four constraints |W₁₂|, |W₂₁| ≤ 1/2 to the two diagonal margins and set B = 2. Every fitting matrix has determinant at least 3/4. Yet I is the average of diag(2,0) and diag(0,2), both rank-one budget atoms. The weighted test cannot exclude their convex hull, so no nonnegative multiplier can certify rank-one infeasibility here. This limitation applies even to the sharp singular-value version.

For raw paired exclusives, each registered all-vs-all comparison is an appropriate linear constraint. Stable complete@k allows different blocking keys and generally represents a disjunction. Excluding any one sufficient completion proposal does not exclude all top-k solutions. The certificate also does not establish how a learned optimizer found a residual or how it will generalize. Related E497 transfers an objective gap through distance lower bounds, E493 concerns null-space movement at fixed width, and RankingMargin bounds held perturbations of a single scorer. Their conclusions concern different questions.

## Replay

Lean checks twelve theorems including the weighted pairing, orthogonal Frobenius identity, Gram bound, rank obstruction, and top-energy specialization under explicit orthonormal factor and spectral-expansion premises. The package leaves existence of a finite matrix SVD to the classical representation theorem. Generated rational fixtures independently verify the examples and edge cases. Lean 4.23.0, built Mathlib at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11 or newer are required.

```sh
sh check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11
```
