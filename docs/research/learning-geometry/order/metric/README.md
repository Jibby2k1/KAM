# Which neighbor should get more weight?

A donor earns a higher similarity score when its residual would help fix the error that **remains after mixing the current donors**. A positive contribution depends on the donor's advantage over the current mixture.

## Exact learning signal

Let $b$ be the frozen base logits, $p=\operatorname{softmax}(b)$ and $y$ the observed label. Use any fixed donor vectors $u_j$. They can be one-hot outcomes minus the respective donor forecasts. For similarity scores $s$, amplitude $a$ and the unweighted donor average $\bar u$, write

$$
w=\operatorname{softmax}(s),\quad m=\sum_j w_j u_j,\quad
q=\operatorname{softmax}(b+a(m-\bar u)),\quad G=\log q_y-\log p_y.
$$

Choosing $b=\log p$ gives the same formula for any strictly positive probability vector. For a score change in direction $d$, the derivative of $w_j$ is $w_j(d_j-\sum_k w_k d_k)$. Consequently

$$
\dot m=\sum_j w_j(u_j-m)d_j,\qquad
g_j=\frac{\partial G}{\partial s_j}
=a w_j\langle e_y-q,u_j-m\rangle .
$$

The fixed average $\bar u$ influences the current prediction $q$. Its own derivative is zero. With positive amplitude, an ascent step on an independent score increases that score if the inner product is positive. The gradient sums to zero. Adding the same constant to all scores leaves the gain unchanged. Identical donor vectors give a zero gradient, and uniform scores give zero gain.

## The learned distance

Let $z_j$ be the fixed difference between query and donor features and $U$ a real matrix. Set $s_j=-\|Uz_j\|^2/2$. Along a perturbation $H$, the score derivative is $-\langle Uz_j,Hz_j\rangle$. The resulting gain derivative is the Frobenius inner product of $H$ with

$$
\nabla_U G=-U\sum_j g_j z_j z_j^\top.
$$

A shared matrix moves many scores together. One positive score derivative alone cannot predict the effect of the full update. At $U=0$, the gain and every matrix directional derivative are zero.

## A stationary point that leaves an improvement available

Consider two donors at scalar offsets 0 and 1. Their residuals are $(1/2,-1/2)$ and $(-1/2,1/2)$. The base is uniform, the observed token is 0, the amplitude is one and $U=r$ is scalar. The scores are $0,-r^2/2$. At $r=0$ the two corrections cancel exactly. For every $r\ne0$, the first donor has higher weight. Its token therefore receives probability above $1/2$, and the gain is strictly positive.

[Example.lean](Example.lean) proves both zero derivative at zero and strict improvement at every nonzero scalar in this example. Zero initialization can prevent movement under a pure gradient update. The example gives no guarantee for a nonzero initialization on other inputs.

## Proof scope

* [Expectation.lean](Expectation.lean) verifies softmax normalization, centering and the derivative of its weighted mean along a differentiable path.
* [Learning.lean](Learning.lean) proves the gain derivative along similarity paths and for each coordinate, and checks the shift and identical-donor identities.
* [Gaussian.lean](Gaussian.lean) proves the matrix formula along every perturbation and for each entry, including the zero-map result.

All identities concern real arithmetic with finite nonempty donor and output sets. Base logits, features, donor vectors, amplitude and candidate membership stay fixed. Joint training, changing the donor set or differentiating a data-dependent bandwidth introduces other terms. The objective is supervised log likelihood. No information estimator, training convergence or effect on unseen data is established.

With Lean 4.23.0 and built Mathlib v4.23.0 and its dependencies on LEAN_PATH, run **bash proof.sh** here. The script uses LEAN_BIN if set. It treats warnings as errors, validates 34 theorem names against the printed axiom reports and admits only propext, Classical.choice and Quot.sound.
