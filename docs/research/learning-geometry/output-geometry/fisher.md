# How much of an edit changes confidence?

For one prefix let p be the base distribution conditional on the eligible tokens. A score edit that multiplies every logit by the same positive factor changes confidence while keeping the ranking. Other edits can distinguish tokens with identical base logits. The projection separates these effects in a local metric.

Center both the proposed edit d and the base scores z under p. Write $x=d-E_p[d]$ and $q=z-E_p[z]$. The categorical Fisher metric on these centered directions is the weighted inner product $\langle x,q\rangle_p=\sum_i p_i x_i q_i$. For positive score variance define

$$\beta=\frac{\langle x,q\rangle_p}{\langle q,q\rangle_p},\qquad a=\beta q,\qquad r=x-a.$$

The remainder r is orthogonal to q. For any coefficient b,

$$E_p[(x-bq)^2]=E_p[r^2]+(b-\beta)^2 E_p[q^2].$$

Thus β uniquely minimizes the weighted squared error. Setting b to zero splits the edit variance into the sum of the parallel and remaining variances. The parallel fraction lies between zero and one when the original edit has positive variance.

## Worked example

Take base probabilities $(1/2,1/4,1/4)$, logits $(\log 2,0,0)$ and edit $(1,1,-1)$. Then $x=(1/2,1/2,-3/2)$, $\beta=1/\log 2$, $a=(1/2,-1/2,-1/2)$ and $r=(0,1,-1)$. The parallel part has variance 1/4 and the remainder has variance 1/2. Only one third of the total variance follows the original logit direction. For the second token the initial saving is $-1/2+1=1/2$. Its gain in the remainder overcomes the adverse parallel component.

## Interpretation and limits

Adding a to the original logits multiplies every gap by $1+\beta$. For β above −1, strict ordering survives. At −1 all scores tie. Below −1 every strict ordering reverses. The term “confidence” therefore needs the sign check. The target's centered score changes add exactly. Finite log-loss savings can interact through the new normalizer. A high fraction alone cannot establish a prediction benefit or a learned causal mechanism.

[Fisher.lean](Fisher.lean) verifies centering, shift invariance, weighted orthogonality, the error identity and its unique minimum, energy and fraction bounds, additive centered target changes, score gaps, reversal and matching a control to a specified squared norm. The projection results accept arbitrary finite real vectors x and q, so apply them to the centered inputs above. The code uses the weighted inner product as a definition. Its identification with Fisher information, the log-loss derivative interpretation, and numerical examples are outside this file. Positive variance of q is required for uniqueness. Zero-weight tokens do not affect the inner product. Rank conclusions apply within the eligible set.

Run `sh fisher.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The [script](fisher.sh) treats warnings as errors and checks the [axiom audit](fisher.log) for all 19 theorems. Each depends only on `propext`, `Classical.choice` and `Quot.sound`.
