# When a three-level score gap forces a value-write gap

Fix exactly three selected keys, stock logits, and payloads \(V_0,V_1,V_2\). On three ordered levels of \(g\), let the target scores add \(f(g)=\log(1+\beta(g-\mu))\) to the stock, with positive mass factors and nonzero \(\beta\). The comparison adds only \(a g+b\) to the same stock. Write \(\gamma>0\) for the gap from the endpoint chord at the middle level and set \(r=\gamma/2\). [Three-level score proof](../three_level/ThreeLevelLogTilt.lean)

Let \(p\) and \(q\) be the target and comparison softmax distributions, respectively. The log normalizers differ by one scalar, which can be absorbed into the affine intercept. The uniform score-gap bound thus produces a coordinate with \(|\log(q_i/p_i)|\ge r\). On that coordinate, \(|q_i-p_i|\ge p_i(1-e^{-r})\). When \(q_i/p_i\ge e^r\), this follows from \(e^r-1\ge 1-e^{-r}\). When \(q_i/p_i\le e^{-r}\), it follows directly.

The exact normalized write is \(W(p)=\sum_i p_iV_i\). If the payloads are affinely independent, their normalized affine combinations are injective by Mathlib's `affineIndependent_iff_eq_of_fintype_affineCombination_eq`. Therefore every allowed affine score yields a different write. This qualitative result needs no specified singular value floor. [Lean proof](ThreeLevelReadoutBoundary.lean)

For a quantitative version, put \(x=q_0-p_0\), \(y=q_1-p_1\) and \(D(x,y)=x(V_0-V_2)+y(V_1-V_2)\). Normalization forces the third coefficient difference to be \(-x-y\), so \(W(q)-W(p)=D(x,y)\). Total variation is at least the difference on any one coordinate, and at most \(\sqrt 2\sqrt{x^2+y^2}\). If \(p_i\ge m>0\) for all three coordinates and \(\|D(x,y)\|\ge\sigma\sqrt{x^2+y^2}\) for all \(x,y\), then

\[
\|W(q)-W(p)\|\ \ge\ \frac{\sigma m}{\sqrt 2}\left(1-e^{-\gamma/2}\right).
\]

In Euclidean payload coordinates, a certified lower bound on the smallest singular value of the two-column matrix \([V_0-V_2,\ V_1-V_2]\) supplies \(\sigma\). A small target mass or nearly dependent columns can make the guaranteed write gap small even when the score radius is measurable.

For a collinear example, \(V=(0,1,3)\) and the two strictly positive normalized rows \((3/32,7/16,15/32)\) and \((5/32,11/32,1/2)\) have exactly the same scalar write \(59/32\). The first row is the finite mass tilt of \((1/4,1/2,1/4)\) at \(\beta=1/2\), \(\mu=5/4\). These two rows demonstrate failure of injectivity. An existing theorem gives conditions under which a softmax in the allowed score span can exactly match value moments. [Value-span theorem](../../value_span_moment/ValueSpanMoment.lean)

Lifting the third payload to \(V_2=(3,h)\) while keeping \(V_0=(0,0)\), \(V_1=(1,0)\) gives the two rows the same horizontal write and a vertical difference of exactly \(h/32\). The figure uses two valid probability rows to illustrate the payload geometry. [Vector figure](../../../../docs/demo/media/three-payload-write-gap.pdf)

![Two valid mass rows give one common write when the payloads are collinear. Lifting the third payload by one unit separates their writes vertically by 1/32.](../../../../docs/demo/media/three-payload-write-gap.png)

The comparison permits every slope and intercept in the fixed score span \(\mathrm{span}\{1,g\}\). A larger score span, a changed selected bank, a nearly collapsed value map, and downstream task outputs are separate questions. This proof concerns exact arithmetic and the write at the designated bank.

~~~sh
sh scripts/replay_inputs/centered_linear_mass_tilt/readout/check.sh /path/to/mathlib /path/to/lean
~~~

Use Lean 4.23.0 and a built Mathlib v4.23.0 checkout at 37df177aaa770670452312393d4e84aaad56e7b6. The replay compiles both modules with warnings as errors and checks the exact printed audit for the nine new statements. [Axiom audit](lean-axioms.txt)

Recreate the figure with Matplotlib 3.11.2. The script checks both example rows with exact rational arithmetic.

~~~sh
python scripts/replay_inputs/centered_linear_mass_tilt/readout/plot_payload_geometry.py --out docs/demo/media/three-payload-write-gap
~~~
