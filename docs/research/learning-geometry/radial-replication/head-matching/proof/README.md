# Matching how far a head moves the residual stream

A distant-value exchange can hurt more in one head because it moves the residual stream farther, because it moves it in a direction that matters to the reader, or both. The [experiment](../headmatch.py) measures displacements **after the attention output projection**, in coordinates shared by the two heads.

## Equal distances at every query

At one query, write $x,y$ for the projected changes from the least-local and most-local heads. Let $r=\min(\|x\|,\|y\|)$. For a nonzero vector define $u(x)=x/\|x\|$, and set $u(0)=0$. Use edits $r u(x)$ and $r u(y)$.

Both have norm $r$. The smaller edit stays unchanged and the larger one shrinks along its original direction. If either is zero both matched edits vanish. When $r=0$ there is no direction to compare. Applied across queries, each edit sequence has the same squared length $S=\sum_i r_i^2$.

## What prediction loss can reveal

Let $F(d)$ be the loss when the whole sequence of projected outputs is perturbed by $d$, with the downstream computation rerun. Let $g_i$ be the linear response at query $i$, such as the corresponding part of the loss gradient at the unedited sequence. Define $R(d)=F(d)-F(0)-\sum_i g_i(d_i)$.

For matched edits $X_i=r_i u(x_i)$ and $Y_i=r_i u(y_i)$, the difference of the two intervention costs equals

$$
F(X)-F(Y)
=\underbrace{\sum_i r_i g_i\big(u(x_i)-u(y_i)\big)}_{P}
+R(X)-R(Y).
$$

If the actual residuals satisfy $|R(X)|\le K S$ and $|R(Y)|\le L S$, the error in using $P$ is at most $(K+L)S$. Thus a projection larger in magnitude than that bound determines the sign. The exact identity allows interactions across queries. The quadratic bounds are hypotheses. They are not measured by matching lengths, and discrete log rank need not vary smoothly.

## What the sham preserves

For the same signed permutation $T$ on both edits, $(Tx)_j=s_j x_{\pi(j)}$ with $s_j^2=1$. Signs cancel in the dot product and the permutation visits each coordinate once. Thus both lengths, the pairwise distance and the cosine for nonzero vectors are unchanged.

The reader stays fixed. For example, negating every coordinate preserves all these quantities while reversing the difference in a linear reader's outputs. The measured specificity is the matched gap minus the sham gap. If their respective projection approximations have error bounds $a,b$, the resulting specificity error is at most $a+b$. A single sham cannot identify a semantic feature or characterize all alternative orientations.

## Numerical and formal scope

The equalities use exact real arithmetic. If implementation errors add $e_x,e_y$ to the matched edits, the length mismatch is at most $\|e_x\|+\|e_y\|$. If rounding changes the two losses by at most $a,b$, add $a+b$ to the gap bound. Estimating those effects requires additional measurements. The code computes the scalings in float64, protects the denominator and casts the edited states back to model precision.

[Match.lean](Match.lean) proves the matching and sequence results in a real normed space, and the signed-permutation results for finite Euclidean coordinates. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) covers 19 theorems with warnings treated as errors.
