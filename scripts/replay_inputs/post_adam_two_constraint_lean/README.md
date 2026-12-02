# E385 · Closest correction to a proposed displacement

Take two unit normals \(g,h\) in a real inner-product space, with \(\rho=\langle g,h\rangle\) strictly between −1 and 1. The two desired first-order inequalities are \(\langle g,x\rangle+\mu_1\le0\) and \(\langle h,x\rangle+\mu_2\le0\). Let the proposed displacement be \(d\), and let \(a,b\) denote its two violations before the correction.

The projected displacement is \(x=d-\lambda g-\eta h\). The checked active-set formula is

| Condition | First multiplier \(\lambda\) | Second multiplier \(\eta\) |
| --- | --- | --- |
| Both stock violations nonpositive | 0 | 0 |
| \(a>0\) and \(b-\rho a\le0\) | \(a\) | 0 |
| \(b>0\) and \(a-\rho b\le0\) | 0 | \(b\) |
| Remaining case | \((a-\rho b)/(1-\rho^2)\) | \((b-\rho a)/(1-\rho^2)\) |

For these correlations the single-positive-multiplier cases cannot overlap. Each multiplier is nonnegative, both are strictly positive in the remaining case, and the constraints are independent. At a boundary both margins can bind even though one multiplier is zero.

Lean verifies feasibility and the exact squared-excess identity for every competing displacement \(y\).

$$
\lVert y-d\rVert^2-\lVert x-d\rVert^2
=\lVert y-x\rVert^2
-2\lambda(\langle g,y\rangle+\mu_1)
-2\eta(\langle h,y\rangle+\mu_2).
$$

Each slack contribution is nonnegative when \(y\) is feasible. Thus \(x\) is the unique minimum-change feasible displacement, regardless of the order of the constraints. The proof needs no completeness or dimension assumption. The exact squared correction size is \(\lambda^2+2\rho\lambda\eta+\eta^2\).

When the unit normals have correlation −1, Lean derives \(h=-g\). A feasible step exists exactly when \(\mu_1+\mu_2\le0\). For \(\rho>-1\), a positive sum of margins forces every feasible step to have norm at least \((\mu_1+\mu_2)/\sqrt{2+2\rho}\), which can become large as the normals approach opposition. These are geometric facts about the prescribed margins. For actual finite-step loss descent, a separate quadratic upper model for each loss is required, and its penalty must be smaller than that loss's scaled margin. For an actual optimizer or model, those are empirical assumptions.

## Replay

Use a built Mathlib v4.23.0 checkout at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Lean 4.23.0.

    ./check.sh /path/to/mathlib /path/to/lean /path/to/python3

The check authenticates the source files, compiles all 25 named theorems with warnings as errors, and audits their standard axioms. The independent exact rational fixture selects a vertex or supporting-line projection without using the active-set formula. It checks 8,400 proposals and 33,600 feasible competitors across seven correlations. It also exercises swap invariance, exactly opposed margins, a sequential clipping failure and a finite-step curvature counterexample. This uses no model weights, training data, or optimizer state.
