# What a broad Gaussian kernel sees first

A broad kernel can reveal different kinds of signal at different orders. Its **initial slope** measures alignment with the original feature coordinates. If that slope vanishes, the **curvature** measures alignment with products of coordinates.

## Four corners of a square

Give each binary pair equal probability. Mark matching bits positive and different bits negative.

| Second bit | First bit 0 | First bit 1 |
|---|---:|---:|
| 1 | −1 | +1 |
| 0 | +1 | −1 |

The positive and negative corners have the same centroid. Each bit alone has zero signed moment. The product of the bits has signed moment ¼. For squared Euclidean distance on the two bits and inverse scale $s$, the score derived below is exactly

$$L(s)=\log\left(1+\frac{(1-e^{-s})^2}{(1+e^{-s})^2}\right).$$

Lean verifies $L'(0)=0$, $L''(0)=1/2$, and $L(s)>0$ for every $s>0$. Append the product as a third coordinate and keep both bits. The new score has $L'(0)=1/8$. The data and labels are unchanged. An existing interaction now appears at first order. The size of the slope depends on coordinate scaling.

## The finite identity

Let $w_x$ be nonnegative weights of positive total mass $W$. Take finite real features $\phi(x)$ and any real signal $m(x)$ satisfying $\sum_x w_xm(x)=0$. A balanced sign is one example. Write $v_x=w_xm(x)$, $r_{xy}=\|\phi(x)-\phi(y)\|^2$ and

$$K_a(s)=\sum_{x,y} a_xa_y e^{-s r_{xy}},\qquad
L(s)=\log(1+K_v(s)/K_w(s)).$$

The sum includes **all ordered pairs**, including repeats. At zero, $K_v(0)=0$ and $K_w(0)=W^2$. In the distance expansion, the two terms containing a single squared norm vanish because they each multiply $\sum_x v_x$. The dot product remains.

$$\sum_{x,y}v_xv_y r_{xy}=-2\left\|\sum_xv_x\phi(x)\right\|^2.$$

Differentiating the finite sum introduces a minus sign. The denominator derivative multiplies the zero numerator, and the derivative of the outer log at one equals one. Therefore

$$L'(0)=\frac{2}{W^2}\left\|\sum_xv_x\phi(x)\right\|^2
=2\sum_f\big(\mathbb E[m\phi_f]\big)^2.$$

The expectation uses probabilities $w_x/W$. The derivative is positive precisely when some signed feature moment is nonzero.

## Where interactions enter

Suppose every first moment vanishes. Write $M_{fg}=\sum_xv_x\phi_f(x)\phi_g(x)$. Now the numerator and its derivative are both zero at the origin. Twice differentiating leaves $L''(0)=K_v''(0)/W^2$. Expanding $r_{xy}^2$, the constant and linear signed moments eliminate every term except the product of the squared norms and the square of the dot product. Thus

$$L''(0)=\frac{2(\operatorname{tr} M)^2+4\sum_{f,g}M_{fg}^2}{W^2}.$$

Curvature is positive precisely when a quadratic signed moment survives. Both derivatives may vanish without establishing independence.

## Boundaries and replay

These derivatives are with respect to $s$ in $e^{-sr}$ at zero. In the common width convention $s=1/(2\sigma^2)$, zero corresponds to infinite width. Natural logs are used throughout. For the local identities Lean allows arbitrary real weights with nonzero total. Probability interpretations require nonnegative weights. Removing diagonal or within-source pairs changes the expansion. The results describe a fixed table and feature map. They supply no training, generalization or prediction-loss guarantee.

Run `bash proof.sh` with Lean 4.23.0 and matching Mathlib on the local search path. The [audit](audit.log) covers 39 statements, with warnings treated as errors. [Distance](Distance.lean) and [Slope](Slope.lean) cover first order. [Quadratic](Quadratic.lean), [Calculus](Calculus.lean) and [Curvature](Curvature.lean) cover second order. [Parity](Parity.lean) and [Product](Product.lean) verify the example and positivity conditions.
