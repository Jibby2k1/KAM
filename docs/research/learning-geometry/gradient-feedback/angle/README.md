# Can five lengths certify a wide angle?

Suppose the measured parameter gap is $X=T+G+D+R$ in a finite-dimensional real Euclidean space. Here T is inherited optimizer motion, G is the response to later clipped gradients, D is the change due to adaptive scales, and R is the reconstruction residual. Lowercase letters denote the five lengths. We require $t>0$ and $g>0$.

The unknown length $z=\lVert T+G\rVert$ must fit two triangles. The vectors T and G give $|t-g|\le z\le t+g$. The equality $T+G=X-D-R$ gives an additional upper bound. Solving the same equality for X, D and R gives three additional lower bounds. Together,

$$
L=\max(|t-g|,x-d-r,d-x-r,r-x-d)\le z\le U=\min(t+g,x+d+r).
$$

Expanding the squared norm gives a cosine that increases with nonnegative z,

$$
\frac{L^2-t^2-g^2}{2tg}\le \frac{\langle T,G\rangle}{tg}\le\frac{U^2-t^2-g^2}{2tg}.
$$

In particular, **if $(x+d+r)^2<t^2+g^2-tg$, then the cosine is below $-1/2$**. This corresponds to an angle greater than 120 degrees. Even placing the scale change and residual in the most unfavorable directions allowed by their lengths cannot remove that conclusion. For example, if $t=g=1$ and $x+d+r=0.8$, the cosine is at most −0.68.

[Angle.lean](Angle.lean) proves the length interval, cosine bounds and strict cosine test from finite real sums. The conversion to degrees, measured lengths and numerical reconstruction are outside the proof. The angle describes parameter motion. It alone gives no sign for the change in prediction loss. [Angle.log](Angle.log) records the axioms for all twelve statements. Run [verify.sh](verify.sh) with Lean and Mathlib 4.23.0.
