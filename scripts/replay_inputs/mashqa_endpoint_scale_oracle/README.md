# When paired direction is identifiable from ranks

Rescaling either question's score row by a positive constant preserves the original candidate order and exact ties. The two-query common-bias oracle depends on the relative cardinal unit of those rows. This exact audit reuses the original 772 MASH-QA pairs and all five frozen fits. It independently reproduces 15,440 rank lists and the full ratio-one equality of the ordinary and conditional direction fields. [Lean endpoint-scale theorem](../retrieval_endpoint_scale_direction_lean/README.md)

| Paired direction measure | Ordinary scores | Inventory-conditioned scores |
| --- | ---: | ---: |
| Native strict reversal | 9.43% | 14.40% |
| Oracle at the original ratio 1 | 52.05% | 52.05% |
| Oracle succeeds at every positive ratio | 9.43% | 14.40% |
| Oracle can succeed at some per-pair positive ratio | 70.18% | 69.20% |
| One fixed ratio across all trials, from 0.9 through 10/9 | 51.17% to 52.54% | 51.71% to 52.49% |
| One fixed ratio across all trials, from 0.5 through 2 | 44.74% to 52.54% | 47.41% to 52.69% |

Every one of the 3,860 component-by-fit trials lacks a cross-exclusive native tie. The all-positive-ratio condition therefore matches raw strict reversal exactly. Allowing a separate ratio per pair gives an optimistic capacity measure with both queries supplied. The common-ratio interval is an exact finite cohort range, including all boundary ties. Neither range selects a deployment setting. At the stored score unit, conditional centering preserves every direction and improves strict reversal as originally measured. [Original one-query intervention](../mashqa_one_query_center/README.md) · [Exact ratio results](receipts/endpoint-scale.safe.json) · [Source and replay](source/README.md)
