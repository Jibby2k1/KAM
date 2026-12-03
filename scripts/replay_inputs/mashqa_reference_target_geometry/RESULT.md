# Reference-targeted coverage on original MASH-QA fit history

The three arms use 235 fixed anchors, 261 selected components and identical ordered quotas over the same 849 candidates. A separate 128-component reference supplies the target directions. All three selections are sealed before constructing contrasts for the original 128-component audit. The projected-lift residual measures ridge uncertainty in the direction of a query–key contrast.

| Selector | Mean reference residual | Mean audit residual | Audit reduction versus same-pool hash |
| --- | ---: | ---: | ---: |
| Hash | 0.737846 | 0.742225 | 0 |
| Raw lift novelty | 0.738181 | 0.741357 | +0.000868 |
| Reference-targeted ridge reduction | 0.724319 | 0.733571 | +0.008654 |

Reference targeting improves the empirical audit residual by +0.008654 versus hash and +0.007786 versus novelty, below the preregistered 0.02 gate against hash. The corresponding reference reductions are +0.013527 and +0.013862. The reported within-stratum coupling gives an upper bound of 1.0 on the change in mean anchor-to-design gain, too loose to certify a reduction at this scale. The new analysis gives a smaller numerical shift of the intended quantity. Training and held evaluation remain unopened. The hash comparator is drawn from the reduced common pool, so its mean differs from E539's hash.

HiPerGator CPU job **53923344** completed. [Prospective protocol](PROSPECTIVE_E545.md) · [Aggregate results](reference-geometry.safe.json) · [Source and generated replay](README.md) · [Earlier fit-width experiment](../mashqa_fit_width_geometry/README.md)
