# Reading the effect of a memory before the model suffix

A compact tokenwise head previously failed to predict how a memory
changes scores downstream. We test whether the exact local residual
difference already contains a direction that the model's own output
weights can read. The comparison uses the same frozen short top-32
support and matched records on historical web, New Zealand, and USDA
panels. [Earlier forecast/effect factorial](KV_FORECAST_EFFECT.md)

At the common post-attention midpoint, the local lens differentiates
the model's final RMS normalization and vocabulary projection. It
centers the predicted score change using its own midpoint probability
distribution. A memory's local effect can then be weighted by the
short forecast or a 320-token forecast. This calculation uses both
candidate attention outputs at the audited layer and the model's
unembedding. It never runs a downstream counterfactual branch.

The full residual is compared with a rank-16 energy projection, its
discarded complement, an orthogonal random rank-16 projection, a
signed permutation and a supervised rank-16 projection. The projected
and permuted directions are rescaled to the full residual norm before
readout. The downstream finite difference is a privileged reference
with the entire FP32 suffix. The two-feature linear calibrators have
24 parameters each, two per layer, and use only training hosts. Their
labels come from independent rounding, shared-base rounding or FP32.

Lean verifies that the difference in two forecast expectations
determines the normalized derivative. Using the same forecast for
centering and evaluation forces the mean derivative to zero. It
also verifies the effect of the RMS normalization stabilizer on
a purely radial direction. [Lean proof](LocalTransport.lean)
· [Axiom audit](LocalTransport.audit)

Logit-lens work asks how intermediate states map to output predictions.
The tuned lens learns one affine translator per layer. Here the
frozen output map reads a *difference* between paired memory states.
The layerwise calibration adjusts two scalar terms, and the held
endpoint scores measure the resulting causal prediction error.
[Belrose et al., Eliciting Latent Predictions from Transformers](https://arxiv.org/abs/2303.08112)

The same scalar score can be written as a hidden-coordinate dot
product. First weight the output rows by the forecast and center
them using the midpoint distribution. Then apply the transpose
of the normalization derivative and contract with the full local
direction. Lean checks the finite sum interchange. This gives a
route to evaluating the score without materializing its tokenwise
effect vector. The current benchmark still uses the explicit
output vectors.

## The discarded directions carry most of the recoverable correlation

![Held local direction correlations and paired next-token effects against the rank-16 and attention controls](../demo/kv-local-transport.png)

| Held effect estimate | Web hosts | New Zealand reports | USDA reports |
| --- | ---: | ---: | ---: |
| Full local direction, frozen lens | 0.139 | 0.139 | 0.212 |
| Energy rank 16, frozen lens | −0.076 | 0.005 | 0.030 |
| Discarded directions, frozen lens | 0.171 | 0.166 | 0.235 |
| Full local direction, shared-label calibration | 0.349 | 0.314 | 0.361 |
| Energy rank 16, shared-label calibration | 0.109 | 0.043 | 0.059 |
| Discarded directions, shared-label calibration | 0.344 | 0.332 | 0.356 |
| Full-suffix finite difference, privileged reference | 0.99978 | 0.99994 | 0.99995 |

Values are pooled Pearson correlations. All lens rows compare with
the shared-base teacher. The full-suffix diagnostic compares with
fully wide endpoints at the same natural half-separation. The frozen
full lens exceeds energy rank 16 on all three sources with
simultaneous paired intervals above zero. Its comparison with the
signed permutation is positive on New Zealand and USDA, with an
interval spanning zero on web. The discarded directions show the
highest point estimates among the frozen local directions.

This result also survives giving every effect vector equal weight.
The mean 32-token cosine for the full local direction is **0.265,
0.251, and 0.245**, compared with **0.026, 0.024, and 0.027** for
the energy rank-16 lens. Across layers the full frozen lens tends to
align better near the output. At layer 21 its correlations are
0.707, 0.429 and 0.470 on the three panels. These per-layer results
are descriptive and use different numbers of held reports or hosts.

## Better direction estimates leave the routing criterion unmet

The calibrated full lens using the 320-token forecast has no resolved
gain over pair attention on web or New Zealand text. It trails pair
attention on USDA by **0.000352 [0.000135, 0.000586] nats/token**.
The equal-parameter comparison with the calibrated rank-16
lens also misses the joint advance rule. Shared-base and fully
wide calibration give very similar correlation and loss. A secondary
fit to the forecast-weighted scalar instead of each individual token
effect also leaves gains over attention unresolved on all three
historical panels. This objective check was designed after the
main outcome was known.

The exact reference scores match **78,848** stored pair outcomes
across the three roles, with zero endpoint error for all checked
rounding modes. HPG jobs **55170172**, **55170239**, **55170579** and
**55170580** completed capture, fitting and held evaluation outside
Bala. Geometry diagnostics and forecast-weighted fits completed as
**55171101** and **55171199**.
[Web aggregate](kv-local-transport-web.json) · [New Zealand aggregate](kv-local-transport-nz.json)
· [USDA aggregate](kv-local-transport-ers.json) · [Geometry and objective checks](kv-local-transport-diagnostics.json)
