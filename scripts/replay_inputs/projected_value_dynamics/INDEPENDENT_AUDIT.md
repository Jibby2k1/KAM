# Independent projected-gradient audit

The diagnostic fixes target \(x_\star=1\), objective \((e^2+\lambda y^2)/2\) with \(e=1-x\), step size \(\eta=4/5\), and projected direction \(p_t=(a_t,b_t)\). Here \(a_t^2=5/[16(t+1)]\), \(b_t^2=1-a_t^2\ge 11/16\), and \(\alpha_t=\eta a_t^2=1/[4(t+1)]\). Every parameter update follows \(p_t\), which preserves the current old-read linear functional with coefficients \((-b_t,a_t)\). The conclusions apply to this moving one-dimensional projector and fixed quadratic objective.

## Always-positive direction

For \(b_t>0\), the residual update has nonnegative coefficients
\[
\binom{e_{t+1}}{y_{t+1}}
=
\begin{pmatrix}
1-\eta a_t^2 & \eta\lambda a_t b_t\\
\eta a_t b_t & 1-\eta\lambda b_t^2
\end{pmatrix}
\binom{e_t}{y_t}.
\]
For \(0<\lambda\le0.6\) and \(e_0=1,y_0=0\), it gives \(e_t>0\) and \(y_t\ge0\). Write \(r_t=a_t/b_t\) for the positive slope and \(m_t=e_t+r_t y_t\) for the invariant evaluated using the current slope. Using the same slope through the step gives \(e_{t+1}+r_t y_{t+1}=m_t\), so the updated slope yields
\[
m_{t+1}=m_t-(r_t-r_{t+1})y_{t+1}.
\]
The slope strictly decreases to zero. Since \(y_{t+1}>0\), \(m_t\) strictly decreases and converges to a nonnegative limit. The objective descends, giving bounded \(y_t\) and \(e_t\to m_\infty\). Also \(y_{t+1}\le (1-11\lambda/20)y_t+\eta a_tb_t e_t\). The final forcing term vanishes, so \(y_t\to0\).

Telescoping from any fixed time \(T\) and applying objective descent gives
\[
e_\infty\ge m_T-r_T\frac{\sqrt{e_T^2+\lambda y_T^2}}{\sqrt\lambda}
\ge e_T\left(1-\frac{r_T}{\sqrt\lambda}\right).
\]
The second inequality uses \(\sqrt{e_T^2+\lambda y_T^2}\le e_T+\sqrt\lambda y_T\), which holds by nonnegativity. At \(T=0\) this recovers the proposed floor \(1-r_0/\sqrt\lambda\) with \(r_0^2=5/11\). The bound is positive at \(T=0\) for \(\lambda>5/11\). For every fixed positive \(\lambda\le0.6\), a finite \(T\) has \(r_T<\sqrt\lambda\) and \(e_T>0\). Thus the always-positive path stalls with a strictly positive asymptotic residual even below the initial-slope threshold.

## Alternating direction

Use normalized residual coordinates \(z_t=(e_t,\sqrt\lambda y_t)\) and \(q_t=(a_t,-\sqrt\lambda b_t)\). The update is \(z_{t+1}=M_tz_t\) with \(M_t=I-\eta q_t q_t^\top\). Since \(\|q_t\|^2\le1\), \(M_t\) is self-adjoint and contractive, and one step reduces \(\|z_t\|^2\) by at least \(\eta(q_t^\top z_t)^2\).

Across two steps at \(t=2k\), let \(R_t\) have rows \(q_t^\top,q_{t+1}^\top M_t\). Energy drop is at least \(\eta\|R_t z_t\|^2\). The second row differs from \(q_{t+1}^\top\) by a multiple of the first and \(\operatorname{tr}(R_t^\top R_t)\le2\). Because consecutive \(b\) signs oppose, the determinant has absolute value \(\sqrt\lambda(a_t|b_{t+1}|+a_{t+1}|b_t|)\). Its square is at least \(55\lambda/[256(t+1)]\). For a \(2\times2\) positive Gram matrix, the smallest eigenvalue is at least determinant divided by trace. Therefore
\[
\|z_{2k+2}\|^2\le
\left(1-\frac{11\lambda}{128(2k+1)}\right)\|z_{2k}\|^2 .
\]
The sum of odd reciprocal integers diverges. The product of these factors tends to zero and intervening steps are contractive, giving \(e_t,y_t\to0\) for each fixed \(0<\lambda\le0.6\).

## Unregularized path

At \(\lambda=0\), \(e_t=\prod_{j=0}^{t-1}(1-\alpha_j)\) under either sign schedule. The harmonic upper bound on its logarithm gives \(e_t\to0\). The elementary \(\log(1-u)\ge-4u/3\) for \(0\le u\le1/4\), together with \(H_t\le1+\log(t+1)\), gives the lower envelope \(e_t\ge \exp(-1/3)(t+1)^{-1/3}\). Hence under always-positive signs each nuisance increment \(\eta a_tb_te_t\) is bounded below by \(c(t+1)^{-5/6}\) for a fixed \(c>0\), a nonsummable series. Thus the residual goes to zero while the nuisance parameter diverges. In the alternating path these increments alternate and their magnitudes decrease to zero, so that path converges to a finite nuisance limit.

## Fixture checks

The archived run passed its fixed numerical decisions. At update 262,144, \(\lambda=0.6\) produced residual 0.78941665 with always-positive signs and 0.01315349 with alternating signs. The proposed initial-slope floor was 0.12961172. For \(\lambda=0\) the two sampled residual paths were exactly equal in the archived code and ended at 0.03606460. The always-positive nuisance value reached 31.78280 and the alternating nuisance value was 0.24281. Orthogonality errors in all archived cells were below \(3\cdot10^{-17}\). A separate normalized-coordinate replay verified 360 scalar samples, 524,288 alternating two-step bounds and objective descent along all cells. The largest absolute replay discrepancy was \(1.83\cdot10^{-12}\).
