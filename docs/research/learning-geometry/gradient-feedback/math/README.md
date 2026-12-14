# How long does a stored gradient keep moving a weight?

Imagine two copies with equal weights. One carries a different gradient average. That difference changes the next update, so the copies can see different gradients afterward, even on identical examples. Those gradients can reshape both the direction and the size of later updates.

![A scalar quadratic. At update twelve the inherited effect alone is about −1.175. Gradient feedback brings the actual gap back near zero. A control that fixes the adaptive scale still changes its future gradients.](transport.png)

This is a worked numerical example. Each copy minimizes $w^2/2$ with gradients clipped to magnitude one. At global step 128 both start at $w=0.5$ and second moment $0.1$. The first moments are $0.3$ and $0$. Use AdamW with $\beta_1=0.9$, $\beta_2=0.95$, learning rate $0.2$, weight decay $0.01$ and $\epsilon=10^{-8}$. Twelve updates after matching, the inherited effect is −1.17538, gradient feedback adds 1.20606, and the scale contribution is −0.09111. Their sum agrees with the observed gap of −0.06044 up to rounding. A small final gap can hide large opposing effects.

## The exact sum

Take one coordinate, with local time zero at the matched endpoint and $t_0$ the number of global steps already taken. Superscript M denotes the first-moment transplant and P the position-only control. Write $\Delta$ for M minus P. Let $g_i$ denote the gradient actually used **after clipping** at local update $i$. Clipping can depend on the entire gradient vector. With $b=\beta_1$ and $c=\beta_2$,

$$
m_i=bm_{i-1}+(1-b)g_i,\qquad v_i=cv_{i-1}+(1-c)g_i^2.
$$

For learning rate $\eta_i$ and decoupled decay coefficient $d$, define

$$
q_i=1-\eta_i d,\qquad
a_i=\frac{\eta_i}{(1-b^{t_0+i})(\sqrt{v_i/(1-c^{t_0+i})}+\epsilon)},\qquad
w_i=q_i w_{i-1}-a_i m_i .
$$

The two copies share the schedule. The adaptive coefficients $a_i$ can differ. Split the first-moment gap into the surviving initial difference and a response to later gradients,

$$
H_i=b^i\Delta m_0,\qquad F_i=(1-b)\sum_{j=1}^i b^{i-j}\Delta g_j,\qquad
\Delta m_i=H_i+F_i .
$$

Add and subtract $a_i^P m_i^M$ in the weight difference. An impulse at update $i$ experiences decay only at later updates, so let $Q_{i,n}=\prod_{j=i+1}^{n}q_j$. The empty product is one. For equal initial weights,

$$
\Delta w_n =
\underbrace{-\sum_{i=1}^n Q_{i,n}a_i^P H_i}_{T_n}+
\underbrace{-\sum_{i=1}^n Q_{i,n}a_i^P F_i}_{G_n}+
\underbrace{-\sum_{i=1}^n Q_{i,n}(a_i^M-a_i^P)m_i^M}_{D_n}.
$$

* **T** transports the inherited difference using the control's adaptive scale.
* **G** tracks later changes of clipped gradients using that same scale.
* **D** accounts for the difference in adaptive scales, evaluated on the transplant's first moment.

The proof uses induction. Each old sum acquires a factor $q_n$. The last impulse enters at full weight. The convention matters. Using the transplant's scale as reference would redistribute the interaction between scales and moments. The combined difference is invariant.

## Reading an intervention

The passive replay $w_n^P+T_n$ feeds the inherited state the control's gradients and adaptive scales. The live clamp Z instead recomputes gradients at its own weights while forcing the control's scale. It starts with the transplant's weights and moments. Thus the transplant minus the clamp is

$$
w_n^M-w_n^Z=D_n-\sum_{i=1}^n Q_{i,n} a_i^P (1-b)
\sum_{j=1}^i b^{i-j}(g_j^M-g_j^Z).
$$

Even a perfect clamp can change future gradients. In the figure the gap between the unrestricted and live-clamp curves at the end is −0.02924, while D alone is −0.09111.

Weight differences do not add linearly in log loss. One can score the eight combinations of T, G and D as endpoint edits and average each marginal saving over six insertion orders. These three credits sum exactly to the loss saved between endpoints. Intermediate combinations may be unreachable through training. A separate comparison of live paths uses three consecutive loss differences across control, passive replay, clamp and transplant. That sum also telescopes, with a different interpretation.

## Scope and verification

[Transport.lean](Transport.lean) checks the finite sums over real coordinates, including clipping-factor differences, bias corrections, feedback, the passive and clamped paths, local defects, a residual bound and loss-credit identities. The code indexes inputs from zero, so input index zero advances the state to local step one. Use standard valid AdamW parameters and positive denominators for the optimizer interpretation. The algebra takes realized gradients and moments as inputs and does not assume that gradients stay equal.

For measured paths, each local residual in the first-moment difference contributes to later weight discrepancies through the same gradient-average recurrence. The theorem named **rounded** adds this accumulated error and local weight residuals exactly, conditional on the observed adaptive scales. Bounding machine precision would require separate bounds on those local residuals. The proof gives no guarantee about prediction quality, convergence or transfer to another corpus.

[Transport.log](Transport.log) records the axioms. Run [verify.sh](verify.sh) with Lean and Mathlib 4.23.0 on the search path. [plot.py](plot.py) regenerates the illustration and checks the recurrence against the explicit sums at every step.
