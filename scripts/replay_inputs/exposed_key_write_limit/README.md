# E723 Global limits from exposed fixed keys

For a fixed finite set of key slots, group identical keys. Group \(g\) has total fixed positive base mass \(W_g\) and within-group base-weighted value \(V_g\). Lean checks that grouping preserves the full write. Within an identical-key group, every query scales all original weights by the same exponential, so the relative weights and the group average are fixed.

Let \(E\) be a nonempty family of groups covering every unweighted linear key-score maximum. For any linear value witness \(a\), put \(m=\max_g a(V_g)\) and \(W=\sum_g W_g\). Every finite query obeys
\[
a(U)\le m-\min_{g\in E}\left[(m-a(V_g))\,\frac{W_g}{W}\right].
\]
A score-maximizing group \(g\in E\) has probability at least \(W_g/W\). The bound follows by writing the payoff deficit as the sum of nonnegative group deficits. If every value maximizer lies outside \(E\), the finite minimum above is strictly positive. This yields a uniform separation over the whole query family.

## Which keys cover the maximum?

Lean verifies that a subset whose keys generate the original convex hull covers every linear score maximum. It also verifies existence of an irredundant generating subset by deleting redundant keys from a finite set. A strictly exposed group belongs to every such hull cover.

In the Euclidean distinct-key case, the extreme points of a finite key hull form just such a cover. To see why, delete a generator whenever it belongs to the convex hull of the others. The hull stays fixed. At termination, each remaining vertex lies outside the compact convex hull of the other remaining vertices. Let \(z\) be its closest point in that smaller hull. The direction from \(z\) to the vertex separates it strictly, since the inner product of that direction with any feasible displacement from \(z\) is nonpositive. A convex combination of vertices different from the exposed vertex itself is therefore scored strictly below it. The singleton case is immediate. This strict-separation explanation identifies the Euclidean vertex set. The Lean global conclusion takes the hull-cover condition directly.

## Exposure and exact examples

If \(g\) is the unique maximizer of a direction's key scores with gap \(\Delta>0\), scaling that direction by \(t\ge0\) gives
\[
\|U_t-V_g\|
\le
D\,\frac{\sum_{j\ne g} W_j}{W_g}\, e^{-t\Delta},
\qquad D\ge\max_j\|V_j-V_g\|.
\]
Lean checks both this estimate and convergence of the write along the exposing linear query ray. The group average is the limiting payload when duplicate keys have distinct values.

For scalar keys \((-1,0,1)\), values \((0,1,0)\), and uniform bases, the true maximum write is \(1/3\), attained at query zero. The general exposed-key certificate gives \(2/3\) on this example. The exact bound uses \(e^q+e^{-q}\ge2\). A strictly positive unrestricted probability row \((1/4,1/2,1/4)\) writes \(1/2\).

The exposed-key payoff certificate concerns a scalar extreme. Joint write reach can still be nonconvex when every key is exposed. Under the E700 antipodal two-value readout, the writes \((8/25,3/5)\) and \((8/25,-3/5)\) are reachable. Their midpoint \((8/25,0)\) violates the exact necessary relation \(2s-1+b^2\ge0\). A rational fixture checks this separate geometry.

## Replay and scope

Run check.sh with absolute paths to a built Mathlib v4.23.0 checkout, the Lean 4.23.0 executable and optionally Python 3.11+. It verifies the source manifest, compiles with warnings treated as errors, checks the axiom audit and reproduces the independent rational fixture. The fixture checks 256 grouped rational rows, exposure-ray estimates, 300 rational three-key exponent points and the antipodal midpoint. The result concerns fixed positive base weights, fixed keys and values, and unconstrained finite linear query scores.
