# When can a contextual correction beat a scalar?

Imagine two positions where the model assigns the rare group probability 0.5 in both. One target is rare and the other is common. The model is already calibrated on average. A constant change cannot help. A feature taking values +1 on the first and −1 on the second can. Increasing the first log odds and decreasing the second by one saves about 0.760 nats in total. The certificate below guarantees at least 0.5 nats before evaluating that step.

## Separate the three effects

Freeze the decoder. At each position let p be its probability for the entire rare group after a shared correction. Let y equal one for a rare answer and zero otherwise. A contextual head shifts every rare logit by the same amount u at that position. Relative probabilities inside each group stay fixed. If q is the new group probability, the [group-bias identity](../rare-token-loss/bias.md) gives

$$
q=\frac{p e^u}{1-p+p e^u},\qquad
g=y u-\log(1-p+p e^u)=(y-p)u-D_{\rm KL}(p\Vert q).
$$

Here g measures the saving in negative log likelihood, in nats. The divergence is between Bernoulli distributions, with the original prediction first. To check the equality, substitute the expressions for q and 1−q in the two logarithms of the divergence. Both contribute the same log normalizer.

Let $u_i=b+a x_i$ for any real feature x. Write $r_i=y_i-p_i$ for the residual and $m$ for the sample mean of x. Summing gives an exact accounting of prediction gains

$$
G=a\sum_i r_i(x_i-m)
  +(b+a m)\sum_i r_i
  -\sum_i D_{\rm KL}(p_i\Vert q_i).
$$

1. The first term rewards alignment with errors remaining after scalar calibration. Divide by sample size to obtain the slope times the empirical covariance.
2. The second rewards correcting a mismatch in the overall event rate. It vanishes on the sample where the scalar matched the mean probability exactly. It can reappear on another source.
3. The last term charges for moving predictions, even when the direction is useful.

A fixed nonlinear head can be analyzed by using its final shift as x with a = 1 and b = 0. A positive gain on a new source could arise entirely from the second term. A report about useful contextual information should quantify all three.

## A finite-step guarantee

For a shift $a x_i$, write $S=\sum_i r_i x_i$ and $E=\sum_i x_i^2$. The [Lean proof](Context.lean) certifies, for any real a,

$$
a S-\frac{a^2 E}{4}\le G\le a S.
$$

The upper tangent follows immediately from the nonnegative divergence. The conservative lower bound uses the reverse identity $D_{\rm KL}(p\Vert q)+D_{\rm KL}(q\Vert p)=(q-p)u$. The proof bounds the reverse divergence below by $(q-p)^2$ using a square-root inequality and Cauchy–Schwarz. Completing the square then bounds the forward divergence by $u^2/4$. This argument needs no small-step assumption.

If E is positive, **there exists an improving coefficient exactly when S is nonzero**. Taking $a=2S/E$ guarantees at least $S^2/E$ total saving. Under exact scalar calibration, centering the feature leaves S unchanged and minimizes E over constant translations. No additional intercept can rescue a nonpositive $a S$ on that calibrated sample. For the opening example, $S=1$ and $E=2$.

The [Lean 4.23.0 audit](context.log) checks 13 statements with warnings treated as errors. The results concern exact real arithmetic, fixed predictions strictly between zero and one, and finite samples. The coefficient chosen from observed residuals gives an in-sample certificate only. Evaluation on unseen data requires freezing the coefficient before inspecting its outcomes. These identities do not establish generalization, the source of a learned feature, or a benefit of any attention architecture.
