# Why reciprocal alignment can move two losses in opposite directions

In the earlier alignment panel, the two recipients' average NLL savings reportedly had opposite signs in **95 of 96 matched fits**. The calculation below gives a possible explanation and a way to check it. The count is an empirical observation from that panel. Lean verifies the mathematics independently of the data.

## A common sign convention

Treat the entire first-layer output of a document as one state. Let $x$ come from CC and $y$ from CS. Let $F$ evaluate the frozen CS recipient and $G$ the frozen CC recipient, including each recipient's own downstream operations. For the fitted orthogonal matrix $Q$, write $Qx$ for the map acting on $x$ (the code uses row multiplication $xQ$). Write $R$ for the reciprocal map, implemented by right multiplication by the transpose. Set $D=Q-I$ and $H=R-I$.

Use the same orientation for both **loss changes**,

$$
A=F(Qx)-F(x),\qquad B=G(Ry)-G(y).
$$

The reported savings are $-A$ and $-B$. Reversing both signs preserves their product. Each comparison starts with the unaligned donor, separate from a comparison with the recipient's own states.

## Where cancellation comes from

When $RQx=x$, expanding $(I+H)(I+D)x=x$ gives

$$
Dx+Hx=-H(Dx).
$$

In row-matrix notation, with $D=Q-I$, this is $D+D^\top=-DD^\top$. If both edit operators have norm at most $\varepsilon$, the displacement sum on a common state is bounded by $\varepsilon^2\|x\|$.

Use linear functionals $g,h$ for the two loss gradients at $x,y$. Define the exact remainders $r=A-g(Dx)$ and $s=B-h(Hy)$. Adding and subtracting the second gradient's response gives

$$
A+B=(g-h)(Dx)+h\big(H(y-Qx)\big)+h(RQx-x)+r+s.
$$

This identity allows imperfect inverses. It separates gradient mismatch, the residual after alignment, inverse error, and failures of the local linear approximations. Taking norms bounds the sum by

$$
|A+B|\le \|g-h\|\|Dx\|+\|h\|\|H\|\|y-Qx\|
+\|h\|\|RQx-x\|+|r|+|s|.
$$

The gradients use the dual norm. Operators use the induced norm. For a single fitted matrix acting across rows, one can take Frobenius norm for the states and spectral norm for the feature transformation.

## When is the effect second order?

Suppose the maps are inverse at $x$ and the two actual steps satisfy $|r|\le K\|Dx\|^2$, $|s|\le L\|Hy\|^2$ for nonnegative $K,L$. Since $\|y-Qx\|\le\|y-x\|+\|Dx\|$,

$$
\begin{aligned}
|A+B|\le{}& \varepsilon\left(\|g-h\|\|x\|+\|h\|\|y-x\|\right)\\
&+\varepsilon^2\left(\|h\|\|x\|+K\|x\|^2+L\|y\|^2\right).
\end{aligned}
$$

Identical states and gradients remove the first line. A mismatch in either can leave a first-order term. Quadratic remainder bounds are assumptions. A gradient at one point does not itself provide them, especially across a clamp boundary. The exact decomposition remains valid for any selected linear functionals.

## A test on a finite sample

For each document $i$ let $u_i$ bound $|A_i+B_i|$ using either bound above. Aggregate all three with the same nonnegative weights, giving $\bar A,\bar B,\bar u$. Then $|\bar A+\bar B|\le\bar u$. A sufficient condition for strictly opposite signs is

$$
\bar u < |\bar A-\bar B|.
$$

Indeed $(\bar A-\bar B)^2-(\bar A+\bar B)^2=-4\bar A\bar B$. Even knowing only $|\bar A|>\bar u$ suffices. This is a deterministic statement for the paired sample. To explain the observed sign pattern, one would need to check the sizes of the individual terms, including numerical residuals, across the fits. A bound evaluated from realized remainders is diagnostic.

**A counterexample.** Rotate $(1,0)$ by opposite small angles and use squared second coordinate as the loss in both directions. Each loss rises from zero to the same positive squared sine. Lean checks examples arbitrarily close to the identity. First-order cancellation can hold perfectly while the remaining changes have the same sign. A frequency of opposite signs alone cannot establish the mechanism or a transfer advantage.

## Verification

[Reciprocal.lean](Reciprocal.lean) proves the identities, norm bounds, finite-sample conditions and counterexample. The algebra applies to continuous linear maps on a real normed space. Orthogonal maps are a special case. The proof assumes exact real arithmetic with explicit allowance for inverse defect. Rounding of the actual state transformations or nonlinear edits would require separate error terms. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. See the [axiom audit](audit.log) for all 17 theorems.
