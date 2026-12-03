# E684 · A sharp secant certificate for fitted logistic ranking

Two schedules with the same weighted unoriented zero-anchor features share an even logistic potential $R$ and differ in their linear descent fields $D_+$ and $D_-$. At interior fits, stationarity gives $\nabla R(w_\pm)=D_\pm$. The resulting difference of fitted weights is the inverse secant curvature applied to the difference in fields. This yields a signed bound for a fixed held score direction.

Use nonnegative feature weights and a fixed positive ridge. Write $F_0=\nabla^2 R(0)$. Suppose every training margin $\phi_i^\mathsf T w$ along the segment between the fits has absolute value at most $B$. It suffices to check the endpoints of each linear margin. The normalized scalar logistic second derivative is

$$
\theta(t)=4L''(t)=\frac{4e^t}{(1+e^t)^2}
=\frac4{(e^{t/2}+e^{-t/2})^2}.
$$

It is even, maximal at zero and has range $\theta(B)\le\theta(t)\le1$ on that interval. With $\rho=\theta(B)=\operatorname{sech}^2(B/2)$, the mean Hessian obeys $\rho F_0\preceq\bar H\preceq F_0$. The fixed ridge satisfies the same relative bounds, and its exact contribution can improve the lower operator bound by $(1-\rho)$ times the ridge. Bach derives classical exponential Hessian comparisons and a Taylor bound for gradient differences. The $\operatorname{sech}^2$ factor here follows directly from the zero-anchor logistic curvature formula and the bounded margins. [Bach, §2.2, Proposition 1, Eqs. (5)–(6)](https://arxiv.org/pdf/0910.4627)

Lean verifies the directional derivatives of the full finite potential and stationarity along every line. It derives the exact finite secant map by applying the scalar mean value theorem to each logistic feature. This avoids a matrix-valued integration dependency. Its per-feature secant coefficient equals the corresponding averaged coefficient when that feature changes along the chord. A feature with zero displacement can use any coefficient in the bracket because its action on the chord vanishes.

## Whiten the role and the force separately

Use $W=F_0^{-1/2}$, $G=W\bar H W$, $u=Wa$ for the fixed held feature contrast and $v=W(D_+-D_-)$ for the changed training force. The real score difference is $a^\mathsf{T}(w_+-w_-)=u^\mathsf T G^{-1}v$. With $L=\rho^{-1}-1$ and $E=G^{-1}-I$, inverse order gives $0\preceq E\preceq LI$. Lean checks this inversion by the completed variational square, under a supplied right inverse for $G$.

Set $b=u^\mathsf Tv$ and $p=\|u\|\|v\|$. The sharp bound is

$$
\frac L2(b-p)\ \le\ u^\mathsf T E v\ \le\ \frac L2(b+p).
$$

For unit directions, polarization evaluates the diagonal forms on $u+v$ and $u-v$. Normalization gives the general result. The two endpoint witnesses are $L$ times the orthogonal projection onto the direction of $\widehat u+\widehat v$ or $\widehat u-\widehat v$. A missing projection direction uses the zero operator. These values are sharp over the entire symmetric bracket $\rho I\preceq G\preceq I$. Indeed, if $P$ is the chosen projection, $G=I-(1-\rho)P$ gives $G^{-1}-I=LP$. A particular realized logistic feature bag may permit a smaller interval.

The fitted score difference is therefore enclosed by $(1+L/2)b\pm (L/2)p$. It is certainly positive if $(1+\rho)b>(1-\rho)p$, and certainly negative if $(1+\rho)b<-(1-\rho)p$. When $p>0$, the positive test is the angular condition $b/p>(1-\rho)/(1+\rho)$. An exact tie at equality is possible. Zero role or force gives zero contrast. For complementary stationary fits with exactly opposite forces, even potential, a unique interior fit in each schedule and no common held score offset, the two absolute margins are opposite. In the more general paired fit, the bound applies to the change in one specified held margin. Certifying a complete ranking requires checking the relevant margins.

## Where the interior certificate stops

On a Euclidean ball, use the KKT convention $D_\pm=\nabla R(w_\pm)+\lambda_\pm w_\pm$. The secant transports the effective force

$$
\Delta D-\bigl(\lambda_+w_+-\lambda_-w_-\bigr),
$$

so using $\Delta D$ alone can give the wrong answer. With the same quadratic Hessian $I$, take $w_+=(4/5,3/5)$, $w_-=(3/5,4/5)$ and positive multipliers $2,1$. The second coordinate of the naive force contrast is $+1/5$. The actual fitted contrast is $-1/5$. In a separate actual one-row ridge-logistic example, comparing margins $w$ and $-w$ with unit weight and unit ridge at radius $1/4$ gives an exact fitted difference $1/2$. The $\rho$-bracket using the uncorrected interior force would claim at least $4/5$. A nonzero base margin can also defeat the origin upper bound because the trajectory can approach the point of maximum curvature.

E669 encloses a single minimizer with a ball and an observed tangent. E674 bounds displacement from a radius-normalized initial step. E681 shows that an unrestricted magnitude regime can reverse a fixed held sign despite a matched initial gradient and Hessian. E684 supplies a positive paired certificate for the actual segment with bounded zero-anchor margins. The scope is finite, fixed comparison geometry. No statistical generalization or model-scale result follows from this certificate.

## Exact replay

The independent rational fixture checks 1,352 sharp inverse-bracket witnesses and 8,788 sampled directional enclosures. A separately scaled $F_0=\operatorname{diag}(4,9)$ changes a whitened baseline of $7/25$ to a valid fitted $-2/25$ at $\rho=1/2$. Another direction has a certified lower bound $2/5$, and a three-dimensional equality control attains a tie. Additional fixtures check exact scalar logistic remainders and both active-ball examples.

    ./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11

Use Lean 4.23.0 with built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. The checker verifies the source, audits every public theorem with warnings as errors and reproduces the rational fixture byte for byte.
