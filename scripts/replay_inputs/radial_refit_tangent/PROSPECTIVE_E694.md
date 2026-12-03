# Local effect of key energy after moment-matched refitting

Freeze a finite co-visible bank, the key coordinate features, and the values. Given strictly positive base weights \(p_i\) of sum one, let \(P_t\) be proportional to \(p_i\exp(t h_i)\). The proposed extra score \(h\) can be the key energy from radial attention or a different registered fixed logit direction. Compare with \(Q_t\), the unique distribution from the fixed-key family \(q_\theta(i)\propto p_i\exp(\theta^\top k_i)\) that has the same key means as \(P_t\). Redundant key dimensions are discarded using their differences. This design covers a prescribed base score and row support. It makes no claim about fitting one shared query map across rows.

Center all candidate scalars under \(p\) and use its weighted inner product. Let \(X\) be the span of the centered key coordinates and \(w=(I-\Pi_X)(h-\mathbb E_p h)\). The predictions at \(t=0\) are

\[
(P'_0-Q'_0)_i=p_iw_i,\quad
\frac{d}{dt}\big(\textstyle{\sum_i}(P_t-Q_t)_i v_i\big)_{t=0}=\mathbb E_p[vw],\quad
\operatorname{KL}(P_t\|Q_t)=\tfrac12 t^2\mathbb E_p[w^2]+o(t^2).
\]

These quantities use the actual score span and remain fixed under an invertible coordinate change or redundant duplication of its generating coordinates. Coordinate-free value visibility follows from the inner product. A value statistic in the span of the keys and constants is exactly preserved at all doses. A statistic equal to \(h\) has maximal unit-weighted first-order read sensitivity after taking its residual. An extraneous frozen readout can be insensitive even when the KL coefficient is positive. An orthogonal value residual only guarantees first-order insensitivity unless it is a matched feature or another exact null is proved. The tuning argument conditions on freely chosen \(q_\theta\) within a row.

## Exact and numerical tests

Use a rational baseline through normalized positive integer weights, 256 seeded banks of 8–12 candidates with 2–4 independent key features, diagonal positive rational metric and \(h=-k^\top M k/2\). Include a separate \(h\) in the key-plus-constant span, and test invertible shear and duplicate-coordinate controls. Certify the projection in exact rational arithmetic, zero total change, zero key mean derivative, value response to \(h\), sign reversal under negation, and the tangent Pythagorean identity. Generate a fixed exact first-order-zero case whose finite output differs unless that stronger statement happens to be true. Do not discard a bank based on its read signal. If the feature lattice happens to have lower dimension, identify the exact span before admission and record any reduction.

On the first 16 admitted banks evaluate positive and negative doses 0.01, 0.005 and 0.0025 with 70-digit arithmetic and residual infinity norm below \(10^{-48}\) for moment fits. Use centered symmetric comparisons for the probability derivative, read derivative and KL curvature. Plot or tabulate max errors and ratios but do not infer empirical uncertainty from deterministic arithmetic controls. All values, base weights and seed rosters are frozen by the published source and no real model is read. Separately preregister a frozen-head physical test if the mathematical fixture passes.

## Derivation and formal scope

Implicitly differentiate the moment equation. In a basis of \(X\), the Jacobian in \(\theta\) is its positive-definite covariance and the right-side tangent is the key covariance with \(h\). This identifies the score tangent of \(Q_t\) as \(\Pi_X(h-\mathbb E_p h)\); subtract the two softmax derivatives. The second-order expansion of \(D(a\|b)\) at \(a=b=p\) along two differentiable normalized positive curves depends only on the tangent difference, with quadratic weight \(\operatorname{diag}(1/p)\). Use the standard real implicit function theorem for smoothness around zero. Lean should check the finite covariance, tangent visibility and quadratic identities under explicit projection assumptions. Label any analytic step handled in prose separately. This generalization of the four-key calculation uses familiar exponential-family information projection and applies it to separating representational divergence from the actual written signal.
