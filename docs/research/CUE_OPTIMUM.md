# How far can the best blend be from halfway?

[Held comparison](GATE_CUES.md) · [Endpoint geometry](CUE_ALIGNMENT.md) · [Midpoint identity](CUE_MIDPOINT.md) · [Plot and calculations](gate_cue_transfer_plot.py)

Two gates disagree. One uses a learned distribution to summarize memory. The other sees just the largest vote and the concentration of the votes in place of those two summaries. On the same articles a 50–50 mixture beats both. **How much room is left for a better fixed weight?**

On these observations, less than **0.118 millinats per token**. We can bracket the peak without evaluating another mixture. The argument below is a retrospective explanation of the measured segment. The three scores and two slopes were specified before scoring. The sharper bounds were developed afterward.

![Five controlled changes and the outer bounds on the log score between two of the gates](../demo/gate-cue-transfer.png)

## What the measured points tell us

Let $q_0,q_1$ be the realized word probabilities from the two gates in each row. They must both be positive. Average each target and each of the three fitted seeds with equal weight. The expectation below denotes this fixed empirical mean.

$$
G(t)=\mathbb E\log\frac{(1-t)q_0+tq_1}{q_0},\quad
S=G'(0),\quad T=G'(1),\quad F=G(1),\quad M=G(1/2).
$$

The same scalar $t$ multiplies the second prediction on every row. This is linear interpolation of probabilities. The log is taken **after** interpolation. The log of each affine probability is concave, so the graph lies above the chords and below both endpoint tangents. It is strictly concave if even one positive-weight row changes. Here $S>0>T$, so the maximum is unique and interior. The tangent intersection alone gives an upper bound of 7.6281 millinats. The slopes say more when combined with the midpoint.

All formulas use nats. Measured scores and derivatives are multiplied by 1,000 for display.

| Starting slope $S$ | Ending slope $T$ | Full gain $F$ | Halfway gain $M$ | Extra over averaging scores $J=M-F/2$ |
|---:|---:|---:|---:|---:|
| 15.216621 | −11.831800 | 1.727511 | 4.018883 | 3.155128 |

## Step 1. Bound the size of the disagreement

Write $r=(q_1-q_0)/(q_1+q_0)$ and $z=2t-1$. Then $|r|<1$. Relative to the midpoint probability the new row probability is $1+zr$ times as large. Hence

$$
G(t)=M+\mathbb E\log(1+zr),\qquad
G'(t)=2\mathbb E\frac{r}{1+zr}.
$$

Set $U=(S-T)/8$. The [midpoint identity](CUE_MIDPOINT.md) gives

$$
2J=\mathbb E[-\log(1-r^2)],\qquad
2U=\mathbb E\frac{r^2}{1-r^2}.
$$

The integral of $1/(1-x)$ from zero to $r^2$ is bounded above by the trapezoid through its endpoints because the integrand is convex. Average that inequality. For the other direction apply Jensen's inequality to $-\log(1-x)$. Together they yield

$$
L=4J-2U\ \le\ \mathbb E r^2\ \le\ 1-\exp(-2J)=B.
$$

Here $L=0.00585840$ and $B=0.00629039$. Thus the root mean square of the signed relative difference is between 0.07654 and 0.07932, rounded. This concerns the probabilities assigned to the observed word. It is not a distance between the full vocabularies.

## Step 2. Recover the sign of a slope we did not record

The missing slope is $d=G'(1/2)=2\mathbb E r$. The full gain gives $F=2\mathbb E\operatorname{atanh}(r)$. Adding endpoint slopes gives $S+T=4\mathbb E[r/(1-r^2)]$. These are two nonlinear measurements of the same signed displacement.

Form the scalar functions

$$
h(r)=2r-3\operatorname{atanh}(r)+\frac{r}{1-r^2},\qquad
g(r)=\frac{r^2}{1-r^2}+\log(1-r^2).
$$

Both vanish at zero. Differentiation gives $g'(r)=2r^3/(1-r^2)^2$ and $h'(r)=r g'(r)$. On either side of zero, integrating from zero toward $r$ bounds $|h(r)|$ by $g(r)$. The key is cancellation of low-order terms. Taking means gives a two-sided certificate,

$$
\left|d-\left(\tfrac32 F-\tfrac14(S+T)\right)\right|\le 2(U-J).
$$

Call these lower and upper bounds $d_-,d_+$. Here they are **+1.29321 and +2.19691 millinats** per unit of the blend. The slope at halfway has to be positive on these rows even though its value was never queried.

## Step 3. Localize the maximum and bound the reward for tuning

For $0\le z<1$, subtract the slope at halfway and use $1-z\le 1+zr\le 1+z$.

$$
d_- -\frac{2zB}{1-z}\le G'(t)
=d-2z\mathbb E\frac{r^2}{1+zr}
\le d_+ -\frac{2zL}{1+z}.
$$

Here $d_->0$ and $2L>d_+$. At the unique zero of the derivative,

$$
\frac{d_-}{2B+d_-}\le z_*\le
\min\left\{1,\frac{d_+}{2L-d_+}\right\}.
$$

Converting back to $t$ gives **0.5466 to 0.6154** after rounding outward. Integrate the upper derivative with $dt=dz/2$. With $z_{\max}$ equal to the right endpoint above,

$$
G(t_*)-M\le
\frac{d_+z_{\max}}2-L\big[z_{\max}-\log(1+z_{\max})\big]
=0.00011798573\ \text{nats, approximately}.
$$

The midpoint therefore earns at least **97.1%** of the best possible gain over the learned gate on this empirical segment. This percentage compares gains. It does not measure accuracy, the fraction of all prediction error removed or the share of available information captured.

## How to read the picture

At any position put $w=|z|$. In both directions away from halfway, integrate the derivative bounds, reversing the slope signs when moving left. The following two curves enclose the true score for $w<1$.

$$
\begin{aligned}
G(t)&\ge M+\tfrac12\min(d_-z,d_+z)+B[w+\log(1-w)],\\
G(t)&\le M+\tfrac12\max(d_-z,d_+z)-L[w-\log(1+w)].
\end{aligned}
$$

The figure intersects these bounds with the chords between measured points, the continuation of the opposite chord as an upper bound, and the two endpoint tangents. Only the black dots were scored. The green area gives outer bounds point by point. The orange strip locates the possible maximum. Neither shading is a statistical confidence interval.

The [Lean file](CueMidpoint.lean) and [axiom audit](CueMidpoint.audit) cover the ingredients described in the [midpoint note](CUE_MIDPOINT.md). The [stationary point extension](CUE_STATIONARY.md) checks the Jensen refinement, weighted slope inequalities and the conditional location bounds in Lean. Differentiation of the aggregate score, existence of the maximum and integration of the envelopes here remain analytical. The empirical numbers use floating-point aggregates from [the frozen run](CUE_HELD_RESULTS.json). This calculation does not choose a deployment weight, price the use of two gates or predict how a mixture will generalize.

[Reproduce the calculation and the 8,854 synthetic checks](midpoint_example/README.md). On the 122 artificial panels that satisfied the sharper sufficient conditions, every derived bracket contained the directly computed solution.
