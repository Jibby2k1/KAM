# A blend can gain from curvature alone

For a realized token, let O, A and C be the ordinary neural, anchored neural and count log probabilities. The count component stays fixed. Write Δ = A − O, x = O − C and R(x) = exp(x)/(1 + exp(x)). The baseline neural share of the probability assigned to this token is r₀ = R(x). Its new share is r₁ = R(x + Δ). Both are strictly between zero and one for finite real inputs.

**Exact result.** For an equal probability blend, the reduction in negative log likelihood is

    log((exp A + exp C)/2) − log((exp O + exp C)/2)
        = r₀ Δ + KL(Bernoulli(r₀) ‖ Bernoulli(r₁)).

The second term measures a change in component responsibility. For every nonzero Δ it satisfies

    0 < KL(Bernoulli(r₀) ‖ Bernoulli(r₁)) < Δ²/8.

Equality at either endpoint occurs exactly when Δ = 0. The upper bound uses natural logarithms. The Bernoulli variables indicate the mixture component given a token. This KL is different from the divergence between the two neural vocabulary distributions.

## Why it matters

Suppose the baseline responsibility is one half on two targets. Increasing one log probability by 0.2 and decreasing the other by 0.2 leaves average standalone log loss and the first-order term unchanged. The average blend still saves log(cosh(0.1)), about 0.00499 nats per target. The count component cushions the loss on one token while the neural component takes a larger share on the other. This example is arithmetic, separate from the observed panels.

Across targets, the mean blend gain therefore splits into the product of mean baseline share and mean Δ, their population covariance, and mean KL. This averaging step is a direct consequence of the identity. The Lean certificate is per target. A positive mean KL alone cannot establish that a model learned where the count predictor was weak. A positive covariance using the changed shares also has a built-in dependence on Δ. Even the baseline share uses the observed target and shares O with Δ. The accompanying experiment tests matched alternatives to this interpretation.

## Proof guide

- `blend` rewrites the actual two log mixtures using H(x) = log(1 + exp(x)). Substituting log R(x) = x − H(x) and log(1 − R(x)) = −H(x) into Bernoulli KL gives `exact_KL`.
- `strict_motion` applies log u ≤ u − 1 to the reciprocal likelihood ratios. The inequality is strict when the two shares differ. Their log odds differ by Δ.
- `dH` and `dR` establish H′ = R and R′ = R(1−R). Along x+tΔ, the gap above the tangent has second derivative Δ² R(1−R) ≤ Δ²/4. The gap and its derivative vanish at zero. Two derivative comparisons against t²Δ²/8 yield `upper`.
- `upper_equality` shows that endpoint contact forces contact along the entire segment. For Δ ≠ 0 this would require R = 1/2 at both one third and two thirds of the segment, hence two different log odds equal to zero. `certificate` collects the identity, bounds and both equality criteria.

No assumptions about model convergence, transfer, gradient updates or token independence are needed. This real arithmetic result does not certify floating-point implementations, empirical effects, or a learned router.

## Recheck

Run `sh proof.sh` in the prepared Lean 4.23.0 and Mathlib v4.23.0 environment. It also supports an already configured Lean path outside the local cache. The script treats compiler warnings as errors and checks every theorem's axiom list. The local verification log records both versions. Only propositional extensionality, classical choice and quotient soundness are accepted.
