# Matched training intervention on shared evidence mass

Two questions can require different answers while sharing some relevant sentences. For those pairs, ordinary uniform positive targets can give the shared sentences different total weights. This test assigns both questions the average of the two original shared weights. A third arm swaps the original weights. All positive labels and candidates stay in place. The three arms use the same archived rank-16 E5 scorer, initial factors, 5,600 fit queries, tape, learning rate 0.003, 256 updates and five seeds. Only 235 source-qualified fit components receive shifted targets.

The original source restriction stopped at **50 of 64** required tuning components. A distinct annotation-only extension found **207**, using the same 383 authorized training-derived tuning components. The extension changes no model input or choice. All numerical tuning diagnostics still use the original 1,000 queries. All 772 unused training assessment components remain in the primary. Each question is scored independently. [Original intervention and gate](../retrieval_shared_mass_reweight/README.md) · [Two separate source decisions](../mashqa_shared_mass_reweight_capacity/README.md)

| Positive weights | Strict reversal | Positive direction after common bias is removed | Complete@5 | Joint@5 | Macro AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary replay | 9.43% | 52.05% | 17.81% | 2.05% | 45.43% |
| Equal shared mass | 9.22% | 52.07% | 17.82% | 1.97% | 45.51% |
| Swapped shared mass | 9.48% | 51.99% | 17.75% | 1.99% | 45.47% |

Equal weighting changes strict reversal by **−0.21 [−0.67, +0.21] percentage points** over ordinary. One of five seeds improves. The strict practical and uncertainty gates miss. Complete@5 and joint safeguards pass. The exact positive-direction endpoint moves **+0.026 [−0.389, +0.466] points**. There are 10 newly positive directions and nine losses out of 3,860 component-by-fit trials. The held shared/unequal subset has **74** components against its **128**-component interpretation floor. Keep the primary inference on the whole frozen role.

The ordinary score arrays and full ranks match the earlier frozen one-query ranker **bitwise** across all five seeds. The baseline replay, two weighting treatments and blinded assessment ran on HiPerGator Joel RTX in jobs **53895893** and **53895894**. Both completed. [Score-field intervention](../mashqa_center_direction_factorial/README.md) · [Fit admission](receipts/bridge.safe.json) · [Fit receipt](receipts/selection.safe.json) · [Blind rank receipt](receipts/rank.safe.json) · [Exact grade and paired strata](receipts/grade.safe.json)

The archives contain the fixed compute and owner grading source. Their manifests cover the generated fixtures and their exact parent sources. Native inputs, owner keys, rankings and trained weights remain in their original protected custody.
