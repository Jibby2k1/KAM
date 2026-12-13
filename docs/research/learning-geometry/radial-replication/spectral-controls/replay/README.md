# The readable direction becomes consequential early

At position 95, removing the centered coordinate increased immediate next-token loss in all 12 final source, architecture and condition averages. The observational ordering was the same across all four comparisons. Supervision gave the largest raw removal cost, then explicit input, then baseline. This is consistent with dependence on a coordinate that the auxiliary objective makes readable. The earlier ordinary-loss experiment found no reliable benefit of training-only supervision against baseline. Sensitivity to an intervention and improvement over baseline are different measurements.

![Four checkpoints](paths.png)

## Final removal cost

Millinats per target, averaged equally over nine paired runs. Each source contributes 512 fixed recipients, one site each. The following-position analysis alters the same earlier state. The first-block state at the following position stays fixed.

| Model and source | Baseline | Input marker | Supervised | Following supervised |
|---|---:|---:|---:|---:|
| Dot XSum | 26.74 | 35.77 | 50.50 | 0.38 |
| Dot arXiv | 57.85 | 75.44 | 93.51 | 1.36 |
| Radial XSum | 24.69 | 32.13 | 49.75 | 0.48 |
| Radial arXiv | 55.04 | 72.28 | 91.75 | 1.28 |

These are costs of editing the first-block state. They do not estimate a total history effect. On the same-token subset with donors from both marker states (144 XSum, 138 arXiv), moving the supervised coordinate to an opposite-state donor incurred 175–313 millinats more loss than a same-state donor. Donor histories can differ in other ways and displacements differ in length. These are descriptive edits.

## Control failure

Only 1.5–5.9% of the final immediate recipients matched sensitivity within a factor of 1.25. Every comparison fails the predeclared 50% coverage floor. Even on matched rows the original signed shams increased mean squared radius while removal reduced it. Do not generalize the restricted contrasts to all recipients. Missing intervals occur when the sparse matched subsets leave too many empty bootstrap draws. The raw effects remain descriptive.

## Audit and amendments

Independent audit · [All immediate measurements](metrics.csv) · [Following position](lag.csv) · [Protocol](PLAN.md).

The first local audit required strictly positive sensitivities. It failed at the following position, where 991 of 221,184 finite differences were exactly zero. The revised audit requires strict positivity at the immediate position, count all zero, near-zero and nonpositive diagnostics separately downstream, and withhold following-position sensitivity conclusions. Some very small effects disappear at float32 resolution. Do not interpret the secondary audit's lag match columns. For all immediate edits, the symmetric KL and half-step checks agreed to within 10% throughout. Corrected a local field-indexing error before producing the main table. All 54 prior decoder traces, 378 checkpoint hashes, 110,592 training rows and 432 intervention arrays passed. An independent recomputation checked final removal means, immediate coverage and matched excess. Restoration copies the original state back. The odds and radius formulas describe ideal displacements before float32 rounding.
