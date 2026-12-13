# Can one weight explain the gain?

Take the ordinary neural model and count table as fixed. Give the neural model one weight x between zero and one for the entire evaluation panel. Even a reviewer who knows every test answer and searches **all** scalar weights cannot drive the loss below the lower bound derived here. If the anchored model beats that bound, adjusting this one weight cannot explain the advantage on this panel.

## A lower bound from two measurements

For token i let pᵢ and cᵢ be the two positive probabilities of the observed token. Its mixture probability is mᵢ(x)=xpᵢ+(1−x)cᵢ. Let F be the mean of −log mᵢ(x) with nonnegative weights wᵢ summing to one. The derivative is

$$
D(x)=\sum_i w_i\frac{c_i-p_i}{m_i(x)}.
$$

Apply log t ≤ t−1 to the positive ratio mᵢ(x)/mᵢ(a). Rearranging and summing shows that every tangent lies below the loss everywhere on the interval,

$$
F(x)\ge F(a)+D(a)(x-a).
$$

This includes both endpoints. If D(0) ≥ 0, weight zero is optimal. If D(1) ≤ 0, weight one is optimal. Any feasible point with derivative zero is optimal, including ties.

Otherwise bracket the optimum with a ≤ b and D(a) ≤ 0 ≤ D(b). Set H=min(F(a),F(b)), W=b−a, M=max(|D(a)|,|D(b)|). The [registered scalar routine](../scalar.py) uses

$$
H-WM\le \inf_{0\le x\le1}F(x)\le H.
$$

The upper estimate is an attained loss. For the lower bound, split the entire interval at (a+b)/2. To the left, the tangent at a can fall at most WM/2 below F(a). To the right the tangent at b can fall at most WM/2 below F(b). This proves the stronger lower bound H−WM/2 and hence the registered one. When the endpoint check succeeds, the routine sets a=b at that endpoint and the two bounds agree exactly.

A further certificate when D(b)>D(a) is

$$
\frac{D(b)F(a)-D(a)F(b)+D(a)D(b)(b-a)}{D(b)-D(a)}.
$$

Multiply the first tangent by D(b) and the second by −D(a). Both coefficients are nonnegative, and the x terms cancel. Divide by the sum of coefficients. This version and the half-width refinement are mathematical checks only. The protocol keeps the original certificate.

## Worked example

Take two equally weighted tokens with neural probabilities (0.8,0.2) and reference probabilities (0.2,0.8). At a=0.4 and b=0.6 the mixture probabilities are (0.44,0.56) and their reverse. The losses are both 0.700400 nats, and the derivatives are −0.146104 and +0.146104. The registered lower bound is about 0.671179. Both refinements give 0.685789. At x=0.5 the derivative vanishes and the exact optimum is log 2, approximately 0.693147.

A hypothetical anchored loss of 0.660 beats the whole family. A loss of 0.695 beats both sampled endpoints but loses to the midpoint. This illustrates why comparing just the evaluated weights can mislead.

## What the test means

The Lean theorem `beats_all` uses the strict test A + margin < lower bound. It implies that the anchored loss A beats every ordinary scalar weight by more than the stated margin. The study uses 10⁻⁷ nats per token and requires each matched fit to pass for the specified comparison. Failure to clear a lower bound alone is inconclusive. The diagnostic concerns a fixed finite panel and fixed component calibration. It says nothing about rank, transfer, retraining, context-dependent weights, or the deployability of a hindsight optimum.

[Blend.lean](Blend.lean) verifies the real derivatives, supporting lines, infimum bounds, endpoint logic and strict comparison for arbitrary finite weighted panels. Inputs must be positive, so no boundary log-zero convention enters. The assumptions do not require sampling independence. The proof assumes a valid sign bracket or sign-certified endpoint. It does not verify the Python routine, bisection control flow, floating-point signs or rounding error. The numerical checks and margin in the [plan](../PLAN.md) are separate safeguards.

Run `sh proof.sh` with Lean and Mathlib 4.23.0 available. [audit.log](audit.log) records 17 checks under warnings-as-errors. Only propext, Classical.choice and Quot.sound occur.
