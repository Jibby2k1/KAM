# E410 · Keep the effective optimizer step invariant under affine centering

Write one output as W h + c. Centering a feature vector at μ means using the bias b = c + Wμ. The coordinate map B sends (W, c) to (W, b), after disregarding any constant initial-weight offset. The slope and bias covector (g, n) becomes (u, n), where uᵢ = gᵢ − μᵢ n.

Fix an effective-coordinate diagonal preconditioner with slope entries dᵢ and bias entry dᵦ. The same preconditioner in centered coordinates is B D Bᵀ. Its action takes one pass over the slopes:

- Centered slope step δᵢ = dᵢ(uᵢ + μᵢ n).
- Centered bias step δᵦ = dᵦ n + Σᵢ μᵢ δᵢ.
- Effective bias step δ𝚌 = δᵦ − Σᵢ μᵢ δᵢ = dᵦ n.

The possible off-diagonal entries are between each slope and the intercept. Their structured action takes linear time in head width. The quadratic form is dᵦ n² + Σᵢ dᵢ(uᵢ + μᵢ n)², so nonnegative effective rates give a positive semidefinite centered preconditioner. Dropping its off-diagonal terms can change the effective function even when the raw intercept gradient is zero. For μ = 2, slope rate 3 and effective covector (1, 0), the invariant physical step is (3, 0). Keeping only the centered diagonal yields the decoded step (3, −6).

The formulas provide a control for the moving-head experiment. Hold the physical moments and preconditioning rates fixed, transform the preconditioner with its slope–intercept terms, and compare with using a centered diagonal only. Match effective weight decay and parameter rounding separately. The Lean identities are one-step exact-real statements. The fixture independently multiplies the dense rational matrix and compares the linear-cost formulas in 645 cases, including empty feature width. Neither check measures learning or verifies the rounded GPU trajectory.

Run check.sh with the pinned Mathlib v4.23.0 checkout and path to Lean 4.23.0. The optional third argument is a Python executable at version 3.10 or later. [Compiler axiom report](lean-audit.txt) · [Exact rational fixture](exact-fixture.safe.json)
