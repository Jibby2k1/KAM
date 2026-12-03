# The joint write envelope for independently queried heads

Use the same four antipodal keys, equal base masses and shared two-coordinate values as in the single-head example. Write the coordinates as horizontal-key mass \(s\) and signed vertical-key mean \(b\). The single-head closure is

\[
  \mathcal H=\{(s,b): -1\le b\le1,\ g(b)\le s\le 1-|b|\},\qquad
  g(b)=\tfrac12(1-b^2).
\]

The strict region formula supplies all points below the upper boundary with positive horizontal mass. The remaining points are limits of such points, including the three value vertices. [Exact single-head reach](../fixed_key_functional_reach/RESULT.md)

## Fixed weights

Let \(k\) heads vary their queries independently in this shared basis. Choose positive scalar pooling weights \(w_j\) with \(\sum_j w_j=1\). A zero weight can be dropped. The pooled closure is the weighted sum of the single-head closures. One inclusion follows by continuity and compactness. For the reverse inclusion, approximate each of the finitely many head writes by finite queries simultaneously.

For a given pooled vertical mean \(B\), the largest possible horizontal mass is \(1-|B|\). The triangle inequality bounds the weighted sum by this value, and giving every head the same mean \(B\) attains it in closure. The smallest mass is

\[
  L_w(B)=\min_{\substack{-1\le b_j\le1\\ \sum_j w_j b_j=B}}
              \sum_j w_j g(b_j).
\]

The slice between these extremes has no gaps. The allowed vectors \((b_1,\ldots,b_k)\) form a convex set. Starting with a minimizing vector and moving along a line to the vector with all entries \(B\) gives a continuous path in the slice by setting each \(s_j=g(b_j)\). At the end, increase each \(s_j\) continuously to \(1-|B|\).

Set \(x_j=(1+b_j)/2\) and \(\alpha=(1+B)/2\). The objective becomes \(\sum_j 2 w_j x_j(1-x_j)\) on the intersection of a box and the hyperplane \(\sum_j w_j x_j=\alpha\). A concave function on this compact polytope has a vertex minimizer. If two coordinates at a point were both strictly between zero and one, shifting one up and the other down with inverse-weight scaling would express the point as the midpoint of distinct feasible vectors. A vertex therefore has at most one fractional coordinate. For one such coordinate \(j\), let \(S\) be the indices of the coordinates set to one, and let \(W_S=\sum_{i\in S}w_i\). The candidates for \(L_w\) are

\[
  2(\alpha-W_S)\left(1-\frac{\alpha-W_S}{w_j}\right),
  \quad j\notin S,\quad W_S\le\alpha\le W_S+w_j .
\]

Take the minimum of all valid candidates. In particular, the exposed face \(s=0\) consists exactly of signed subset sums of the fixed weights. Lean checks the compact-fiber optimizer, exact pivot formula and face statement. [Lean weighted minimizer](../weighted_head_vertex/README.md) · [Lean face theorem](README.md)

## Equal weights

For \(w_j=1/k\), put \(f=k(1+B)/2-\lfloor k(1+B)/2\rfloor\). Every vertex minimizer has the same cost, so

\[
   L_k(B)=\frac{2f(1-f)}{k}.
\]

The lower boundary is globally 1-Lipschitz. For any weights the same bound follows by moving a minimizing vector monotonically to a new mean. To increase \(B\), move all coordinates a common fraction toward \(1\), and use \(-1\) when decreasing it. The weighted sum of absolute coordinate changes is the change in the mean. On \([-1,1]\), \(g\) is 1-Lipschitz, so applying this construction in both directions gives \(|L_w(B)-L_w(B')|\le|B-B'|\).

For a face target \((0,B)\), the exact distance in coordinate \(L^1\) to the pooled closure is \(L_w(B)\). Indeed, every feasible \((s,B')\) has \(s+|B'-B|\ge L_w(B')+|B'-B|\ge L_w(B)\). The point \((L_w(B),B)\) attains this bound. The worst boundary error for equal heads is \(1/(2k)\), reached halfway between adjacent face points. For two equal heads, the face points are at \(-1,0,1\) and the target \((0,1/2)\) misses by exactly \(1/4\). Lean checks the exact two-head finite range, closure and distance at every point along the vertical face. [Exact two-head envelope](../equal_head_write_envelope/README.md)

Two heads with a pooling weight allowed to vary cover the whole vertical face in closure by concentrating on the opposing vertical keys and setting that weight to \((1+B)/2\). The derivation isolates fixed scalar pooling on identical keys and values. Per-head learned output matrices, a shared query that couples the heads, or a changing mask give different attainable sets.

Every scalar projection of each individual head still fills its full interval in closure. Those scalar intervals recover the convex hull and discard its interior and boundary gaps. This example complements the sufficient reachability condition for Minkowski sums of head polytopes. [Single-head scalar theorem](../scalar_joint_write_coverage/README.md) · [Fel et al.](https://arxiv.org/html/2510.08638v3#A10.SS4)
