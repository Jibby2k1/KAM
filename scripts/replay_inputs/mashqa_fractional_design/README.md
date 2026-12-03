# What could a different exact-quota observation design achieve?

E569 replays the original fit-history geometry from 235 fixed anchors, 849 candidate additions and exactly 261 slots in 117 strata. The target moments are the same 128-component reference and reserved 128-component audit used previously. A Schur complement reduces the target gain to the marginal block conditioned on the anchors. Three numerical evaluations of the full-pool gain agree within 8 × 10⁻¹⁶.

| Existing fit-history moment | Full-pool ceiling above archive hash |
| --- | ---: |
| Reference | 0.0571932 |
| Audit | 0.0565531 |

The smaller tested ceiling is the full-pool one for both moments. The candidate quota bound using the exact zero lower spectral bound is looser. These rounded measurements leave room above the registered 0.02 threshold. E569 does not rerun a selector, train a model or use held assessment labels. [E569 safe aggregate](e569-ceiling.safe.json)

The [fractional dual proof](../fractional_ridge_ceiling_lean/README.md) gives a stronger way to test this headroom while preserving every quota. In an exact four-direction duplicate fixture, the sharper fractional upper bound is 2/3, the best discrete design achieves 1/2, and the earlier ceiling is 1.
