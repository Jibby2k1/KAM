# E700 · Can another dot query match the write itself?

A probability-optimal refit and a function-optimal refit solve different problems. Freeze the four antipodal keys \((e_1,-e_1,e_2,-e_2)\), the complete common visibility and zero fixed key bias. A pure dot may choose either effective query coordinate freely. Freeze the four values \((1,0),(1,0),(0,1),(0,-1)\). The head writes the x-axis mass \(s\) and y-axis signed mean \(b\). The axis-signed mean \(a\) on x is unobserved by this readout.

## Exact region and witness

All strictly positive source rows write in the triangle \(0<s,\ |b|<1-s\). Dot probabilities on opposite keys have equal pair products, hence require \(a^2=2s-1+b^2\). Conversely, when the latter is nonnegative, choose \(a\) as its square root. The triangle implies \(a<s\), so the four probabilities \((s\pm a)/2,(1-s\pm b)/2\) are strictly positive. Their products agree, giving an exact plain dot realization. Test the missing open region and a nonconvex pair of feasible outputs whose midpoint is infeasible.

Use the same four input keys with the radial metric \(\operatorname{diag}(2,1)\). The three unit queries \(e_2,-e_2,e_1\) give the same complete orders and ties as the corresponding diagonal dot score. For the first query the radial target has sign mean \(a=0\) and product ratio \(\exp(-1)\). It therefore satisfies \(2s-1+b^2<0\), even though output coordinates have dimension two and the dot width is also two. Permit a separate width-two re-embedding of the keys using the two written value coordinates, which can match the full triangle under the E691 moment argument. Fixed key and arbitrary-key conclusions need separate labels.

## Distance to the feasible region

Let \(g(b)=(1-b^2)/2\). For a target \((s_0,b_0)\) below \(g\), the nearest feasible point in ordinary Euclidean output units has the same sign of \(b\) as \(b_0\) and lies on \(s=g(b)\). For \(b_0\ge0\), its absolute \(b^*\) uniquely solves

\[
\tfrac12(b^*)^3 + (\tfrac12+s_0)b^* = b_0.
\]

Indeed \(b^*\) lies between \(b_0\) and \(\sqrt{1-2s_0}\) when \(b_0>0\); the stationary condition of the squared distance along the boundary gives the cubic. The polynomial is strictly increasing. Values below \(b_0\) or beyond the upper endpoint cannot be closer. With \(b_0=0\) the closest point is \((1/2,0)\). The strict triangle and feasibility ensure that the closest boundary output is realized by a finite dot row. The numerical fixture should enclose the score and Euclidean gaps with directed rational arithmetic, and check nearby competitors only as an independent implementation diagnostic.

## Scope

The unit witness concerns exact one-head value writes under fixed keys and fixed payoffs. A diagonal dot can retain every candidate ordering while any dot query on those same keys misses the write. This does not imply a fixed learned model's reachable queries cover their free allowable query family. Downstream predictions introduce still another map from the actual output space. The achieved distance uses the written feature unit declared above, not an invariant under changing its scale.
