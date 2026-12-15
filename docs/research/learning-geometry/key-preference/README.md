# One offset, two descriptions of attention

A learned offset can look like a change in the location where a feature bends. The identical scores can also be described by shifting the query and giving each key an additive score. The distinction matters when interpreting a trained model. Measuring the position of a bend alone cannot tell us which explanation is responsible for good predictions.

## A one-dimensional example

Take query q = −0.4, offset b = 0.6 and response q + 0.8 |q + b|. The result is −0.24, so key −1 beats key +1. Now add the offset to q before applying both terms. We get 0.2 + 0.8 |0.2| = 0.36. Key +1 wins. Subtract 0.6 times each key from its score. The score becomes −0.24 times that key again, even though the activation now has no offset. [Move the offset and compare the probabilities](https://www.raulv.dev/KAM/results.html#key-preference).

## The identity for an entire head

In a paired head write the final query as

    z(q,b) = q + W (φ(Vq + b) − μ).

Choose any c solving Vc = b. If V is invertible this is always possible. Move c into the query projection bias. The feature input is unchanged, while the direct query path gains c. Thus

    z(q+c,0) = z(q,b) + c
    score(q,b,k) = score(q+c,0,k) − cᵀk / √d.

This works for any φ. The second term depends on the key, independently of the current query when layer inputs and keys are held fixed. It is a preference over keys in the present context. Keys themselves can depend on surrounding tokens. A causal mask also changes which keys are available.

## An information-theoretic reading

Let r be the softmax after the query shift alone and let p recover the original distribution. For each allowed key i set dᵢ = −cᵀkᵢ/√d. Multiply rᵢ by exp(dᵢ) and renormalize to obtain pᵢ. The relative odds between two keys change by exp(dᵢ−dⱼ). If all allowed keys have the same correction, the probabilities do not change at all.

There is a way to measure this influence without inspecting the normalizing constant. On the common allowed support the log ratio log pᵢ − log rᵢ equals dᵢ plus a constant. Multiply by pᵢ−rᵢ and sum. The constant cancels because both distributions sum to one.

    KL(p ‖ r) + KL(r ‖ p) = Σᵢ (pᵢ−rᵢ) dᵢ.

This symmetric divergence measures the tilt between two attention distributions, not a gain in next-token accuracy. [Shift and odds identities](Prior.lean) · [Axiom audit](Prior.log) · [Finite-sum cancellation given the log ratio](Odds.lean) · [Axiom audit](Odds.log).

## Numerical checks

We reused curve parameters and centers from 64 trained variants at two ages. For each of the two blocks we supplied 64 synthetic sequences of 32 queries and keys per head from a standard normal distribution, reused across checkpoints. We applied a causal mask. The following are means over the 128 block measurements per age before compensating the shift.

| Update | Total variation | Symmetric KL in nats |
|---|---:|---:|
| 128 | 0.00843 | 0.000488 |
| 512 | 0.01152 | 0.000917 |

We computed the divergence after inspecting total variation. The two calculations of symmetric KL differed by less than 8.3 × 10⁻¹⁷. Restoring the correction recovered the original probabilities within 1.2 × 10⁻¹⁵ in double precision. We also inserted the learned curves and centers into otherwise initial two-block decoders. On two training windows, the largest absolute discrepancy in final logits after compensation was below 2.3 × 10⁻¹⁵. These are identity checks. The random inputs cannot establish how often a trained model uses this preference on real text.

[Aggregate results](summary.csv). The tilt column is mean total variation and mean_shift is the expectation difference on the right side of the identity. Maxima cover raw score error, probability error, direct reweighting error, compensated decoder logit error and divergence disagreement.
