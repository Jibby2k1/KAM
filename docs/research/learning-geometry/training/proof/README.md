# What a training × memory interaction measures

**A reader can look more responsive to memory because it learned to cancel the edit.** In the example below the interaction is positive for every answer, yet both readers give exactly the same forecast when used as trained.

## Four predictions at the same position

Fix the visible context, memory, vocabulary and evaluation position. Reader A trained without the edit. Reader B trained with it. Let $P,Q$ be their respective forecasts with the edit switched off. Assume all probabilities are positive. Add exactly the same vector $d$ to either reader’s logits.

| Reader | Edit off | Edit on |
|---|---|---|
| A | $P$ | $T_dP$ |
| B | $Q$ | $T_dQ$ |

Write $Z_P=\sum_i P_i\exp(d_i)$ and $(T_dP)_i=P_i\exp(d_i)/Z_P$. At observed token $y$ the log gain in nats is

$$
G_P(y)=\log(T_dP)_y-\log P_y=d_y-\log Z_P .
$$

**Subtracting the gains cancels the answer term.** [Interaction.lean](Interaction.lean) proves

$$
I=G_Q(y)-G_P(y)=\log\frac{Z_P}{Z_Q}.
$$

The interaction is positive exactly when $Z_P>Z_Q$. It is zero exactly when the two normalizers agree. Adding a constant to all edit coordinates leaves it unchanged. Skipping the edit on both arms contributes zero.

This statement holds at fixed $P,Q,d$. The edit must stay the same within the comparison. Changing the inputs, memory or gate in response to a new answer can change the interaction. The separate gains and the actual deployment comparison $\log(T_dQ)_y-\log P_y$ still depend on which answer occurred.

## Why repeated votes matter

Each of three memory rows adds $1/3$ to the score of its own observed token. Repeated votes accumulate. Let $n_i$ be the vote count for token $i$ and $M_k(P)=\sum_{i:n_i=k}P_i$. Grouping by count gives

$$
Z_P=1+M_1(P)(e^{1/3}-1)+M_2(P)(e^{2/3}-1)+M_3(P)(e-1).
$$

[Scatter.lean](Scatter.lean) proves the formula from three indexed additions, allowing duplicates. Only the weighted sum of group masses matters. Moving probability between tokens with the same count has no effect. With votes for X, X, Y the extra mass is $P_X(e^{2/3}-1)+P_Y(e^{1/3}-1)$. Reporting only the probability assigned to tokens with at least one vote would miss this distinction.

## A positive interaction with zero end-to-end gain

Suppose X and Y are equally likely answers and all three memories vote for X. The edit is $(1,0)$. The ordinary reader predicts $(1/2,1/2)$. A reader that has learned to compensate starts at $(1/(1+e),e/(1+e))$. Its own logits favor Y by one unit. Adding the vote restores exactly equal chances.

| True answer | Edit gain on ordinary reader | Edit gain on compensating reader | Interaction |
|---|---:|---:|---:|
| X | +0.37989 | +0.62011 | +0.24023 |
| Y | −0.62011 | −0.37989 | +0.24023 |

The entries are rounded nats from $Z_P=(1+e)/2$ and $Z_Q=2e/(1+e)$. The ordinary reader without the edit and the compensating reader with the edit both assign each answer 50%. The same positive interaction appears even on Y, where turning on the votes hurts both forecasts.

## When cancellation is optimal

Assume the true conditional law $R$ is strictly positive and each reader can represent any positive forecast for this input. The reader must have enough information to anticipate the offset. Maximize expected log probability at this input. With $V_R(P)=\sum_i R_i\log P_i$,

$$
V_R(R)-V_R(P)=D_{\rm KL}(R\Vert P)\ge 0,
$$

with equality exactly at $P=R$. Thus the ordinary optimum is $P=R$. The edited optimum satisfies $T_dQ=R$. The inverse tilt $T_{-d}$ gives the unique solution $Q=T_{-d}R$. If the original logits represent $R$, subtracting $d$ implements that solution up to a constant.

The interaction has the same value for every answer, so averaging it under $R$ leaves it unchanged. At these two optima the edit restores the compensating reader’s deficit and moves the ordinary reader away from its optimum. Therefore

$$
I=D_{\rm KL}(R\Vert T_{-d}R)+D_{\rm KL}(R\Vert T_dR).
$$

[Compensation.lean](Compensation.lean) proves strict positivity for nonconstant $d$. A constant edit leaves all predictions unchanged. This is a population optimum under the stated information and capacity assumptions. It does not show that a finite reader reached that optimum. If memory reveals information a reader cannot anticipate, the pointwise inverse may be unavailable.

## Sensitivity to the edit

Keep the original forecasts fixed and change the edit to $d+tv$. Differentiating the finite sum of exponentials gives

$$
\left.\frac{dI(d+tv)}{dt}\right|_{t=0}
=\mathbb E_{T_dP}v-\mathbb E_{T_dQ}v .
$$

The gradient in logit coordinates is therefore $T_dP-T_dQ$. Differentiating the slope along $u$ as the edit moves in direction $v$ gives $\operatorname{Cov}_{T_dP}(u,v)-\operatorname{Cov}_{T_dQ}(u,v)$. [Sensitivity.lean](Sensitivity.lean) checks the two directional derivatives. The training parameters stay fixed throughout this calculation.

## What to compare in an experiment

Report the four log scores and compare **B with memory against A without memory** for the end-to-end question. Compare B with memory against A with the identical memory to measure the additional value of training with it. The interaction measures how the response to the edit changed. Its sign alone cannot establish better prediction, useful retrieval or learned compensation.

For bits per byte, sum the per-position interactions and divide by the common byte count times $\log 2$. The label cancellation requires matched positions and weights. This algebra does not extend automatically to top-one accuracy or differences of perplexities.

## Verification

Use Lean 4.23.0 with built Mathlib v4.23.0 and its dependencies on LEAN_PATH. Run **bash proof.sh** here, optionally setting LEAN_BIN to the Lean executable. The [verification script](proof.sh) treats warnings as errors and compares all 42 theorem names with the [axiom audit](audit.log). Only propext, Classical.choice and Quot.sound are permitted. Decimal values in the example illustrate the exact identities. No model scores are used.
