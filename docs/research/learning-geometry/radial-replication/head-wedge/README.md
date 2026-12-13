# Three head penalties fit in a 60° wedge

Take a single report and two fits. Each head receives a loss penalty for restricting access to three positions. Sort each triple from lowest to highest. This compares the weakest, middle and strongest responses even when the underlying heads exchange places.

## What to draw

For the sorted triple \(x=(a,b,c)\) let \(u=b-a\) and \(v=c-b\). Plot

\[
P(x)=\left(\frac{u+v}{\sqrt 6},\frac{u-v}{\sqrt{18}}\right).
\]

The horizontal coordinate measures the total range. The vertical coordinate locates the middle head relative to the midpoint of the other two. The horizontal axis represents equal spacing. The lower edge means the bottom two heads tie. The upper edge means the top two tie. Since \(u,v\ge0\), the absolute slope from the origin is at most \(1/\sqrt3\). Both edges meet at the all-equal triple.

This picture retains the exact centered RMS distance. In Lean, `plane` gives the dot product in these coordinates and `isometry` gives the squared distance, writing both with squared scale factors to avoid square roots. Store the mean separately to recover absolute levels.

## Three contributions to a matched comparison

Write \(r=\|P(x)\|\), \(s=\|P(y)\|\) and \(d=P(x)\cdot P(y)\). Each radius is the population standard deviation across the three penalties. With the first triple ordered, checking all six permutations of the second gives

\[
\min_\pi \frac{1}{3}\sum_i(x_i-y_{\pi(i)})^2
=(\bar x-\bar y)^2+(r-s)^2+2(rs-d).
\]

The terms measure a common shift, a change in spread and a change in relative spacing weighted by both spreads. `sorting` proves the ordered pairing minimizes this cost, including ties. `minimum` packages the six explicitly enumerated possibilities. Reindexing the first triple into sorted order just relabels the summands. The formal minimum assumes both triples have already been sorted.

For gaps \((u,v)\) and \((u',v')\), `gram` gives

\[
(rs)^2=d^2+(uv'-vu')^2/27.
\]

This proves nonnegative shape cost. Sorting further implies \(9d\ge |uv'-vu'|\), so **shape is at most \(rs\)**. Equivalently, nonzero sorted profiles have centered correlation at least one half by construction. High correlation after sorting can therefore be partly mechanical. Shape vanishes exactly when the gap determinant is zero, including a zero radius. A tiny shape cost can reflect low spread even with a large angle.

The bound is sharp. Compare \((0,0,1)\) with \((0,1,1)\). Both radii are \(\sqrt{2}/3\). The shift costs \(1/9\), spread costs zero and shape costs \(2/9=rs\). The total is \(1/3\). Across a panel, average the individual bounds, giving mean shape at most mean \(rs\). The bound does not carry over unchanged to differences between conditions.

## Scope and checks

This formalizes the per-report real-number calculation in the [geometry study](../order-geometry/RESULTS.md). Sorting independently per report erases physical head identity. The geometry alone cannot identify a stable circuit, a causal effect of training order, or an improvement in prediction. Lean checks the algebra and inequalities, including the extremal example. Floating-point clipping, model arrays, statistical intervals and the Python implementation remain outside the proof.

The interactive plot uses the opposite vertical sign, a reflection preserving distances and angles.

Run `sh proof.sh` with the local Lean 4.23.0 and matching Mathlib environment. The audit lists all eleven named theorems, each depending only on propext, Classical.choice and Quot.sound. Compilation treats warnings as errors.
