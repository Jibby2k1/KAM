# What can component swaps tell us about a continuous path?

**The two methods nearly agree on the reader. Even perfect agreement of every corner and every value along the path would not force that result.** A component's credit depends on how preference changes when that component moves alone, including at points between the corners.

![Preference perturbation and differences between attribution methods](comparison.svg)

## The opened experiment

At update 1,024 the joint feedforward share was 0.007 to 0.104 percentage points lower on XSum and 0.142 to 0.299 points higher on arXiv than its six-order average. Both patterns hold across dot and radial readers and both fixed embedding tables. The largest absolute difference in credit was 0.001505 nats per target. A joint estimate can therefore be very close to the order average even when the individual swap orders disagree noticeably.

[The independent comparison](compare.py) recomputes all eight means from the [48 orders](../xpiecepaths-v1/orders.csv), checks the [original reader credits](../xpiecereader-v1/edges.csv), and aligns the gap and joint estimates with the [interpolation cells](../xpieceinterpolate-v1/cells.csv). See [full values](comparison.csv). These are descriptive comparisons on opened data. The earlier damage veto remains in force. Neither closeness nor the sign pattern demonstrates transfer, exact equality or a causal share of native performance. Numerical refinement does not certify the true neural integral.

## The exact calculation

Fix an embedding table. Let x be the fraction of the feedforward change, y attention and z the remaining reader parameters. Zero denotes delayed and one immediate. The scalar F is preference. For the x credit define m(y,z) = F(1,y,z) − F(0,y,z).

* In the six swap orders x goes first twice, last twice and between the other groups once in each order. Average credit is [2m(0,0) + m(1,0) + m(0,1) + 2m(1,1)] / 6.
* Along the joint path credit integrates the partial slope in x at (t,t,t). The other coordinates stay fixed when taking this derivative.

For F₀ = B(y,z) + x(a + by + cz + dyz), both calculations give a + (b+c)/2 + d/3. This covers every three-variable polynomial affine in each coordinate separately. B can be arbitrary for this one coordinate's result. Relabeling gives the other credits for a multiaffine polynomial.

Now add **6k(x−y)x(1−x)**. It vanishes on both x faces and the entire plane x=y. Every discrete swap and the entire diagonal trace survive unchanged. Yet the extra x slope along the diagonal is 6kt(1−t), integrating to k. For F₀=x and k=1, every swap gives 1 while integrated x credit is 2. The polynomial is smooth and its y slope cancels the excess. The total gap stays 1. In particular even the minimum and maximum discrete increments need not bound integrated credit.

## What Lean checks

[Attribution.lean](Attribution.lean) defines partial slopes by two-sided punctured difference-quotient limits and integration by the limit of uniform left Riemann sums. It proves uniqueness, the finite quadratic sum and limit, the six-order value, agreement at k=0, the exact displacement for all real k, invisibility on the specified faces and plane, and the explicit counterexample. It proves the Simpson panel identity for any quadratic slope. The resulting slopes are polynomials, so these Riemann limits have the usual integral meaning. No general equivalence of integration libraries or smoothness theorem is claimed. The iff statement is restricted to this perturbation family. The proof does not assert that a reader implements this family or that every nonlinear function gives disagreement.

Run `lake env lean -DwarningAsError=true Attribution.lean` with the local Lean 4.23.0 toolchain and Mathlib v4.23.0, and `python3 -B compare.py` with the three neighboring CSVs. [Audit](audit.log) lists only propext, Classical.choice and Quot.sound for all ten results. The formal proof and the empirical reduction are separate. No new training or held data were used.
