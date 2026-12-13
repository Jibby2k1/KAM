# How much can the two training weights change a probability?

A neural forecast p may be trained both to work alone and to complement a fixed partner c. If p were optimal for that objective at one prefix, which target distribution q would it imply? The answer is an inverse map. Its largest possible distortion of any event probability is

    λ(1−β) / (1+√(βλ))².

Here β is the standalone fraction of the loss, and λ is the partner's share of the blend. The result holds for 0 < β ≤ 1 and 0 < λ < 1 on every finite vocabulary. Two outcomes suffice to attain the bound. The same number is the exact worst-case total variation distance, defined as half the sum of absolute changes.

**Example.** Give the standalone forecast half the loss and the partner half the blend. The bound is 1/9. If p = (1/3, 2/3) and c = (1, 0), the inverse map gives q = (4/9, 5/9). The first event gains 1/9 and the second loses 1/9.

## Why this map corresponds to training

Assume p has positive coordinates. The partner c may have zeros. Both distributions sum to one. Score a proposed positive forecast z using the weighted negative log loss

    J(z) = −Σᵢ qᵢ [β log zᵢ + (1−β) log((1−λ)zᵢ+λcᵢ)].

For an individual coordinate x and its partner y, call the bracketed expression the score. Its slope is

    β/x + (1−β)(1−λ)/((1−λ)x+λy).

At a stationary point of the constrained objective, the target-weighted slopes must coincide. The reciprocal of this slope at pᵢ is

    uᵢ = pᵢ ((1−λ)pᵢ+λcᵢ) / ((1−λ)pᵢ+βλcᵢ).
    qᵢ = uᵢ / Σⱼ uⱼ.

The reciprocal identity and the implication from equal weighted slopes to this normalized q are proved in inverse_slope and stationary. The latter takes the equal-slope condition as a hypothesis. For the converse, apply log t ≤ t−1 to each log ratio comparing z with p. This bounds each score improvement by the slope times zᵢ−pᵢ. With the displayed q the weighted slopes agree, so these linear terms sum to zero. If any coordinate changes, its standalone inequality is strict because β is positive. Thus p is the unique minimizer among strictly positive forecasts, as proved directly in strict_minimum.

## A bound for each event

Write w = 1−λ, b = βλ and k = λ(1−β). Then w+b+k = 1 and uᵢ = pᵢ + hᵢ, with

    hᵢ = k pᵢ cᵢ / (w pᵢ + b cᵢ) ≥ 0.

For event A let a = p(A) and t = Σᵢ∈A hᵢ. A tangent inequality controls how much extra weight the event can receive. For x = pᵢ and y = cᵢ the following identity has a nonnegative right side.

    k (b x + w a² y)(w x + b y) − (w a + b)² k x y
        = k b w (x − a y)².

Divide by w x + b y and sum over A. Because c(A) ≤ 1, this gives (w a+b)t ≤ k a. Outside A every additional weight is nonnegative, so the normalizing sum is at least 1+t. Consequently

    q(A) − a ≤ (a+t)/(1+t) − a
             = t(1−a)/(1+t)
             ≤ λ(1−β) a(1−a) / [a + βλ(1−a)].

This event envelope is exact for every 0 < a < 1. Choose p = (a,1−a), c = (1,0) and take A to be the first outcome. All partner weight lies inside A, the square vanishes there and the extra weight vanishes outside. See tangent, inside, event and binary_gain.

## Maximizing and attaining the bound

With s = √(βλ), complete the square.

    a+s²(1−a) − (1+s)² a(1−a) = ((1+s)a−s)².

The event envelope therefore never exceeds λ(1−β)/(1+s)². Equality holds at a = s/(1+s). A complement bounds losses as well as gains. For the event where qᵢ ≥ pᵢ, the excess is exactly half the sum of absolute coordinate changes because both distributions have mass one. This proves the total variation bound. The same binary construction attains equality. Theorems event_abs, maximum, attained, tv_upper and tv_attained verify these steps. At β = 1 the bound is zero for every event.

## Assumptions and audit

The geometric bounds extend to nonnegative p by assigning zero extra weight at x = y = 0. The bonus is bounded above by kx/b when y is positive, which explains this convention. The optimization theorems require positive p and positive competitors so that no log of zero enters their claims. The binary extremizer uses a partner with a zero coordinate. A limiting argument for partners restricted to strictly positive coordinates is outside this formal proof.

This is a bound on the inverse map at a fixed prefix. It supplies no guarantee that a trained model has reached the optimum, that its target estimate is accurate, or that its most likely token is unchanged. It does not bound unbounded log loss from total variation alone. The proof treats real arithmetic and uses no trained model or held data.

[Weights.lean](Weights.lean) is self-contained apart from Mathlib. It covers the general two-weight derivation and uses a tangent argument related to the separate equal-weight proof. Run `sh proof.sh` in a Lean 4.23.0 environment with Mathlib v4.23.0. The [compiler and axiom audit](audit.log) checks all 27 statements with warnings treated as errors. Only propositional extensionality, classical choice and quotient soundness appear.
