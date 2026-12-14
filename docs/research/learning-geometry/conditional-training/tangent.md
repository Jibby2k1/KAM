# Keeping the chance of a new token fixed

A model can improve its choice among previously unseen token IDs while inadvertently increasing the probability that the next token is new. A single scalar subtraction can prevent that shift at the output.

![Synthetic test of first-order and exact corrections](geometry.png)

## The derivative

Fix one prefix. Let U be the nonempty set of absent token IDs, m their combined probability with 0 < m < 1, and p the probability distribution conditional on U. Change only the logits in U by t times a vector d. In real arithmetic the new mass is

$$
M(t)=\frac{m Z(t)}{1-m+m Z(t)},\qquad Z(t)=\sum_{i\in U}p_i e^{t d_i}.
$$

Differentiating at zero gives $M'(0)=m(1-m)\langle p,d\rangle$. The first-order test therefore weights each logit change by its conditional probability. This is different from asking whether the changes sum to zero.

For the negative log-likelihood conditional on U, the direct logit descent direction for an absent target y is $d=e_y-p$. Its entries sum to zero. Its probability-weighted sum is $p_y-\sum_i p_i^2$. With m = 1/2, p = (3/4,1/4) and the first target, the update is (1/4,−1/4) and the mass derivative is +1/32.

## Why a tangent is insufficient

The closest Euclidean direction with zero mass derivative is

$$
u=d-\frac{\langle p,d\rangle}{\langle p,p\rangle}p.
$$

For every other tangent vector w, the squared distance from d to w equals the squared distance from d to u plus that from u to w. This proves uniqueness of the projection. In the example u = (0.10,−0.30). It changes the relative logit gap by 0.40 instead of 0.50.

If all conditional probabilities are positive, every nonzero tangent direction strictly **increases** group probability at any nonzero finite step. Indeed, $e^s \ge 1+s$ with strict inequality away from zero. Summing over the group yields $Z(t)>1$. The blue curve in the figure has zero slope at its minimum and rises on both sides.

## Exact correction

For base logits x restricted to U and any additive proposed edit d, compute

$$
c=\operatorname{LSE}(x+d)-\operatorname{LSE}(x),\qquad x'_i=x_i+d_i-c\quad(i\in U).
$$

Here LSE denotes the logarithm of the sum of exponentials over U only. Leave every seen logit alone. Since $c=\log\sum_i p_i\exp(d_i)$, the absent exponential mass returns to its original value. The full normalizer and each seen probability remain unchanged. Within U the distribution equals the ordinary softmax of the proposed logits x+d. The correction preserves every proposed pairwise difference. This holds for arbitrary d, including a learned low-rank residual.

## Verification and limits

[Tangent.lean](Tangent.lean) contains 20 results checked by Lean 4.23.0 with Mathlib v4.23.0. Run `sh tangent.sh` with Lean and Mathlib on the environment paths. The [audit](tangent.log) requires warnings as errors and the exact standard axiom list. The example and the [figure](geometry.svg) use fixed numbers. [Plot script](figure.py) checks finite-step mass and gap conservation numerically.

These claims concern an output operation on one fixed prefix and fixed base logits. A model with shared trainable parameters or Adam preconditioning need not follow the direct logit direction. To keep seen probabilities equal to a reference throughout training, freeze the base model or independently enforce the same base outputs. Floating-point implementations require tolerance checks. If U is empty the implementation should skip the edit. Nothing here guarantees improvements among unseen tokens or transfer to new documents.
