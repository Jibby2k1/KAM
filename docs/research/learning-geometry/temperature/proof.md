# Why inverse-temperature calibration has one answer

Fix a finite vocabulary, a finite set of positions and one observed token per position. Freeze all scores before looking for a common multiplier β. A multiplier below one softens predictions. A multiplier above one sharpens them. Conventional temperature is the reciprocal of β when β is positive.

## A variance measures curvature

For a single row of scores z and observed token y, define

    Z(β) = Σᵢ exp(β zᵢ)
    pᵢ(β) = exp(β zᵢ) / Z(β)
    ℓ(β) = log Z(β) − β zᵧ.

The last expression equals the negative log probability of y. Let μ = Σᵢ pᵢ zᵢ. Differentiating each exponential gives Z′ = Zμ and hence ℓ′ = μ − zᵧ. When the observed token has a higher score than the forecast’s own expected score, a small increase in β improves that row.

Differentiating the normalized probabilities gives pᵢ′ = pᵢ(zᵢ − μ). Their derivatives sum to zero, so

    ℓ″(β) = μ′(β) = Σᵢ pᵢ(zᵢ − μ)².

This variance is nonnegative. Every finite logit receives positive probability, so a single row with two unequal logits makes the summed curvature strictly positive for every finite β. For example, scores (1, 0) at β = log 3 give probabilities (3/4, 1/4), mean 3/4 and curvature 3/16.

## Finding the scale

Sum the row losses to obtain L. The same minimizer applies to the mean for a nonempty panel. If every row is constant across tokens, L is constant in β. Otherwise L is strictly convex. On a closed finite interval [a, b] with a < b, exactly one multiplier minimizes L.

| Condition | Minimizing multiplier |
|---|---|
| L′(a) ≥ 0 | a |
| L′(b) ≤ 0 | b |
| L′(a) < 0 and L′(b) > 0 | The unique interior root of L′ |

The increasing derivative justifies bisection in the last case. The interval matters. If every observation is the unique highest-scoring token and the vocabulary has at least two tokens, finite sharpening can always improve log loss. There need not be a finite optimum on an unbounded domain.

## What happens to rankings?

For any positive β, multiplication by β and exponentiation preserve all strict comparisons and all ties. Dividing by a common positive normalizer preserves them as well. With a fixed tie rule, unblended top-1 predictions and reciprocal ranks therefore cannot change in exact arithmetic. Log loss can change.

Mixing probabilities after scaling breaks this guarantee. Consider two eligible tokens with scores (1, 0). Give a fixed count distribution (0.1, 0.9) one eighth of the conditional probability mixture.

| Inverse temperature | Original probability of A | Mixed probability of A | Mixed winner |
|---|---:|---:|---|
| log(51/49) | 0.51 | 0.45875 | B |
| log 3 | 0.75 | 0.66875 | A |

The first token wins before mixing at both scales. The added distribution favors the second token strongly enough to overturn only the softer preference. This example concerns ordering within the eligible set. A common positive group mass leaves this pairwise ordering unchanged.

## Verification and limits

[Temperature.lean](Temperature.lean) establishes 31 results including the log and exponential derivatives, loss and variance identities, convexity, strictness, flat case, bracket optimum, order and tie invariance, and a rank reversal after mixing. The optimum theorem applies to ordinary cross-entropy before the probability mixture. It does not establish convexity of a mixed objective, the numerical accuracy of a solver, absence of floating-point rank changes, or transfer to new documents. The numerical examples and discussion of unbounded domains illustrate the results.

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [axiom audit](audit.log) checks every theorem in order with warnings treated as errors, permitting only propext, Classical.choice and Quot.sound.
