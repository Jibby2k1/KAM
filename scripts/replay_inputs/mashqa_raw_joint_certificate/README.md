# One shared scorer can reverse all 772 raw evidence pairs

Each MASH-QA question separately scores its original fixed candidate bank as \(q^\top(I+W)k\). Two endpoints succeed when each strictly ranks its exclusive annotated evidence above the other endpoint's exclusive evidence. The experiment uses the same frozen 384-dimensional E5 feature carriers as the earlier learned and paired-direction comparisons. All 772 target labels enter the numerical construction.

Introduce one auxiliary threshold per query. A strict separation on any finite roster allows one common rescaling of the full effective matrix, then an endpoint threshold between each pair of groups. One inequality per exclusive position leaves 11,680 signed constraints. A 2⁻²⁴ ridge Cholesky solve of the tensor-feature Gram matrix proposes a shared full residual. The thresholds are discarded. The verifier checks raw comparisons on the original binary32 carriers using exact integers. Quantized low-rank factor products preserve their stated residual rank bound.

| Candidate built with target labels | Strict endpoints out of 1,544 | Strict pairs out of 772 | Strict pairs also complete@5 |
| --- | ---: | ---: | ---: |
| Full shared residual | **1,544** | **772** | **136** |
| Rank at most 64 | 1,468 | 698 | 56 |
| Rank at most 16 | 718 | 196 | 13 |

The full residual certifies the entire raw reversal target, resolving the 194 pairs left open by the earlier matrix-free proposal. Positive direction can use the finite relation between two query embeddings and has a separate rank-at-most-64 certificate for all 772. The lower-rank raw counts are witnesses for the tested truncations. The required residual rank remains open. Complete@5 also requires the shared supports and scores against background, so it passes for only 136 strict pairs with this full witness. No answer reader was run.

The witness establishes expressibility on a finite roster. It uses the assessment labels and gives no evidence about generalization. The shared models trained separately still recover 5.05% and 6.74% raw strict reversal under directional and ordinary training, respectively. [Exact E510 certificate and collision audit](receipts/capacity.safe.json) · [Source](E510_SOURCE.tar.gz) · [Earlier exact-search lower bound](../mashqa_joint_raw_capacity/README.md) · [Train-only comparison](../mashqa_native_direction_capacity/README.md) · [Paired-direction capacity](../mashqa_joint_direction_capacity/README.md)
