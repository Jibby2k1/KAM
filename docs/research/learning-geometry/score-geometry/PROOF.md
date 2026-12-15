# From a score edit to a continuum of loss bounds

Let x be a vector of scores, v the average learned change on the fitting contexts, and y the observed next token. Subtract t v with 0 ≤ t ≤ 1. The loss is

    L(t) = log ∑ᵢ exp(xᵢ − t vᵢ) − xᵧ + t vᵧ.

The loss cannot lie above the straight line between its endpoint values. One way to see this is to differentiate twice. The curvature is the variance of v under the current softmax probabilities, so it is nonnegative.

The Lean proof uses no calculus. Starting from exp(x) ≥ 1+x, it proves the tangent bound at any point and combines two tangents into an exponential chord bound. Normalize both endpoint score vectors by subtracting their own log-sum-exp. The sums of exponentials are now both one. Applying the chord bound token by token, then summing, gives a sum at most one at the interpolated normalized scores. Taking logs proves convexity of log-sum-exp. Subtract the correct token's score, an affine function, and average over examples.

[Logit.lean](Logit.lean) proves the softmax loss bound. [Link.lean](Link.lean) applies it to one shared bias vector, averages over a nonempty finite dataset and proves that if the full correction preserves at least half the gain, half correction preserves at least three quarters. This is a sufficient condition. [Segment.lean](Segment.lean) derives scalar inequalities for endpoints with uncertain estimates. [Compiler and axiom checks](link-build.log).

All statements concern fixed scores, targets and edits. Averages over models with different v also obey the same inequality by averaging each model's inequality separately. The implementation estimates statistical uncertainty from paired samples. Lean does not verify the resampling, optimizer, floating-point values or future performance. The proof applies to interpolating logits. We do not apply it to the earlier short-model probability mixture.

## When can a shared edit help?

Write p for the ordinary probability distribution and qₜ for the distribution after subtracting t v. For the observed next token y, the exact saving is

    loss(p,y) − loss(qₜ,y) = t (Eₚ[v] − vᵧ) − KL(p || qₜ).

The first term measures whether the edit initially favors the observed answer. The second charges for moving probability mass. To derive it, take the log ratio of qₜ and p. Its normalization constant is the same across tokens. Subtract the expectation of this log ratio under p to cancel the normalizer. That expectation is negative KL.

The KL term is nonnegative. If the answer's shift vᵧ is already at least the forecast average Eₚ[v], no positive amount of this subtraction can improve that answer's log loss. The same argument holds after averaging the identity across targets, so the sign of the mean slope has a direct interpretation. A positive slope permits an infinitesimal gain but can be overwhelmed by KL at a finite step. [Cost.lean](Cost.lean) checks normalization, nonnegativity of KL, the exact identity and the single-target no-gain condition. [Audit](Cost.log). The averaging and infinitesimal interpretations are mathematical consequences outside that file.
