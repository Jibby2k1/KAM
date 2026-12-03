# Equal fit-reference score change leaves the transfer gap

The archived ordinary and directional MASH-QA residuals differ in observable size by about 13.21× under independent reference pairing and 12.19× under same-inventory pairing. Choose doses only from that original fit-reference aggregate. Within each pairing law, match both to the original directional magnitude and to the original ordinary magnitude. The registration also includes swapped-label and rank-16 controls. Every scaled RMS lies within the verified relative tolerance 2⁻¹⁵. [Reference energies](../score_reference_energy/RESULT.md) · [Frozen scale arithmetic](operating-points.safe.json)

Evaluate the exact affine interpolation of ordinary stored logits on the same 401 ConditionalQA pairs. The approximate deployed scale is therefore represented by scored endpoints in the archive, with no rerendered features or model weights. Exact stable ranking recovers all earlier baseline metrics. The following entries are directional and ordinary, respectively.

| Reference and anchor | Paired direction /401 | Raw strict /401 | Both complete@5 /401 |
| --- | ---: | ---: | ---: |
| Product, directional magnitude | 214 / 215 | 31 / 29 | 6 / 6 |
| Same inventory, directional magnitude | 214 / 215 | 31 / 29 | 6 / 6 |
| Product, ordinary magnitude | 203 / 215 | 25 / 20 | 6 / 4 |
| Same inventory, ordinary magnitude | 206 / 215 | 26 / 20 | 6 / 4 |

At the smaller matched magnitude the swapped-label control gives 215 paired directions under both references. At the larger magnitude it gives 184 under the product and 190 under the joint law. Directional falls short of a five-point advantage against both controls at all four locked operating points. At the larger anchor it still wins five to six additional raw reversals and two additional complete pairs versus ordinary. This is an observed metric dissociation on a reused assessment. It supplies no new predictive interval or model advantage. The original E581 transfer decision and separate E588 global dose ceilings continue to apply. [All arms and evidence recall](receipts/matched-energy.safe.json) · [Prior exact score-line ceilings](../conditionalqa_exact_dose/RESULT.md)
