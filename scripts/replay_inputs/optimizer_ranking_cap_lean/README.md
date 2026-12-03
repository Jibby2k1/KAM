# E669 · A certified training gradient bounds unseen rankings

Fix an affine retrieval score on a shared coefficient vector. A held target–rival margin has the form b + ⟨a, x⟩. The candidate features, score anchor and comparison direction stay fixed. Suppose a convex training loss is minimized over the Euclidean ball ‖x‖ ≤ r. At the computed feasible point u, a gradient g gives the affine tangent lower bound. Any minimizer x satisfies

```text
f(u) + ⟨g, x − u⟩ ≤ f(x) ≤ f(u).
```

Thus all minimizers lie inside the ball on the same side of the tangent cut. A nonzero stored gradient ĝ with a certified norm error ‖ĝ−g‖ ≤ η gives the safe cut ⟨ĝ,x−u⟩≤2rη. To see the error term, multiply the gradient error by the largest possible distance between two feasible states. Write n = −ĝ/‖ĝ‖ and t = ⟨n,u⟩ − 2rη/‖ĝ‖. The possible minimizing scores are enclosed by ‖x‖≤r and ⟨n,x⟩≥t. When η=0, the tangent gap is ‖g‖ times the distance from the cutting plane to the cap tip. This uses the same linearization as the Frank–Wolfe gap. [Jaggi, ICML 2013](https://proceedings.mlr.press/v28/jaggi13.html) · [Prior safe-region optimization work](https://proceedings.mlr.press/v37/fercoq15.html)

## Bound margin signs directly

For a nonnegative cut multiplier μ, any x in the cap obeys

```text
⟨a,x⟩ ≤ ⟨a+μn,x⟩ − μt ≤ r ‖a+μn‖ − μt.
```

Use −a for a lower bound. If b plus the lower bound is strictly positive, the target beats the rival at every feasible minimizer. Require this for every rival in a lane to certify a strict lane success. For any direction, μ=0 recovers the original ball bound. For t≥0, an inexpensive symmetric bound around t n has radius √(r²−t²). A directional bound can recover the sign even when that symmetric bound crosses zero.

When 0≤t<r, the exact upper bound has two cases. If r a/‖a‖ lies in the cap, it attains r‖a‖. Otherwise write a=A n+B e for a unit e perpendicular to n and B≥0. Put ρ=√(r²−t²). The cap edge point t n+ρ e attains A t+Bρ. The multiplier μ=B t/ρ−A is nonnegative in the active branch and certifies that value. For a negative parallel direction A n, the point t n attains A t directly, including in dimension one. A positive parallel direction uses the tip and the zero direction has zero support. For a cap reduced to its tip, evaluating the point supplies the entire interval.

## Why the exact tangent cut is sharp with only tangent information

Every feasible strict-side point x, where ⟨g,x−u⟩<0, can be a global minimizer of a convex quadratic with the observed tangent. Set c=−⟨g,x−u⟩ and define f(v)=d+d²/(2c), where d=⟨g,v−u⟩. It has the same first-order term at u with a quadratic remainder. Its minimum occurs when d=−c. Lean checks that the excess at v is (d+c)²/(2c) and that the Jensen difference is the nonnegative weighted variance of the scalar d. Mix a boundary point with any feasible strict-side point using an arbitrarily small positive weight. Feasibility, strictness and continuity then give sharp suprema over the exact cap in closure. A boundary extremum need not be attained by a minimizer with the stated tangent. For an approximate gradient, the intermediate bound is η‖x−u‖. Replacing it by 2rη enlarges the set conservatively. A single known training gradient does not identify the held margins inside the cap.

## Worked score interval

Take r=1 and a cut requiring the first coordinate to be at least 3/5. A margin with offset −1/2 and direction along the cut normal lies in [1/10, 1/2]. The same offset and a perpendicular direction give [−13/10, 3/10]. A label can still go either way on the perpendicular direction even though the feasible optimizer set is the same. The independent Fraction fixture checks 328 directional support/attainment cases over 650 disk candidates, 22 explicit convex quadratic witnesses and a rounded-gradient example. These are generated diagnostics. The theorem constrains optimization uncertainty for the stated fixed score chart and training objective. It gives no population generalization claim.

## Replay

Use built Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6` with Python 3.10 or newer.

```sh
sh check.sh /absolute/mathlib /absolute/lean /absolute/python3
```

The checker verifies all 18 Lean statements with warnings as errors and audits standard axioms. It replays the rational fixture independently.
