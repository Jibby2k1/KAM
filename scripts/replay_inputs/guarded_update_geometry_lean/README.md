# Preserve an update's length under one linearized guard

Let $d$ be the actual optimizer displacement and $h$ be a gradient of the retention loss. The linearized change is the dot product $hcdot d$. If it is positive, subtract the guard direction from the update and rescale the remainder:

$$
u=d-rac{hcdot d}{lVert hVert^2}h,qquad
widehat d=rac{lVert dVert}{lVert uVert}u .
$$

For a nonzero remainder, $widehat d$ has the original length and zero guard dot product. It is the unique closest displacement to $d$ among vectors of that length with nonpositive guard dot product. In fact, for any such candidate $x$, the removed direction contributes a nonpositive quantity to $dcdot x$. The remaining term is at most $lVert uVertlVert dVert$ by Cauchy–Schwarz. The normalized remainder attains that value. Since $x$ and $widehat d$ have the same norm, maximizing the dot product is equivalent to minimizing squared distance from the native update.

The cosine between the native and guarded moves is $lVert uVert/lVert dVert$. A control with the same dot product against the native displacement and the same length changes the displacement by exactly the same Euclidean distance. A collinear active guard has zero tangent remainder and falls outside the unique construction. The claim concerns one gradient and one realized update. For example, a move from $(0,0)$ along the second coordinate leaves the linear change in $f(x,y)=x+y^2$ at zero, yet raises its finite loss by the square of the move. Effects on fresh examples and after repeated updates require measurement.

Run `sh check.sh "$mathlib" "$lean" "$lake"` to compile with Lean 4.23.0 and Mathlib v4.23.0 with warnings as errors. The audit covers thirteen statements with standard axioms. The independent Python fixture checks the nearest-displacement condition on exact rational points in the plane. [Lean source](GuardedUpdateGeometry.lean) · [Axiom audit](lean-audit.txt)
