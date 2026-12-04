# How much of a late update lies outside the early operator plane?

Treat each composed residual-to-residual value operator as a vector with the Frobenius inner product. An invertible change of hidden adapter coordinates cancels inside the composition. This lets us compare the whole linear operator over training in the common residual coordinates.

For two operators $A,B$, the squared difference is the sum of a squared norm change and an angular term,

$$
\|A-B\|_F^2=(\|A\|_F-\|B\|_F)^2+2(\|A\|_F\|B\|_F-\langle A,B\rangle_F).
$$

The checked identity needs no low-rank assumptions. A growing operator can therefore move far in norm while preserving its direction. The existing head-level receipts already give both terms.

For the four-age comparison, normalize the whole operator at each step to $q_t$. Set $a=q_{64}$, $b=q_{128}$ and $x=q_{256}-q_{192}$. Removing the early plane from this late chord leaves the part orthogonal to both early observations. With $c=\langle a,b\rangle_F$, $u=\langle a,x\rangle_F$ and $v=\langle b,x\rangle_F$, the coefficients of the early projection solve

$$
\begin{pmatrix}1&c\\c&1\end{pmatrix}\begin{pmatrix}\alpha\\\beta\end{pmatrix}=\begin{pmatrix}u\\v\end{pmatrix}.
$$

The squared length of the residual is

$$
\|x\|_F^2-\frac{u^2-2cuv+v^2}{1-c^2}.
$$

This formula applies to an independent reference pair. It uses only inner products of four whole operators. Near an already aligned pair, the denominator can magnify numerical error. The analysis separately checks the early span and compares with the projection in orthonormal coordinates. Report the late chord itself alongside the residual. A short chord and a large chord within the early plane can both produce a short residual. [Three finite Lean statements](EarlyOperatorSpan.lean) · [Axiom audit](types-axioms.txt)
