# Observable size of the frozen MASH-QA update

Use the original 235 E495 fitting components, 470 query occurrences and all 23,588 query–candidate occurrences. The reference samples a component, one of its two observed queries, and an ordered distinct contrast between items in its complete inventory. Independently re-pairing the two marginal laws yields the product reference. Keeping the query and contrast from the same inventory yields the joint reference. An exact second-moment calculation accounts for 349,121,640 product occurrences and 1,485,624 joint occurrences under the specified weights. No validation, assessment or support keys enter this replay. [Coordinate-invariant metric and nullspace](../reference_score_energy_lean/README.md)

| Frozen update | Product RMS | Same-inventory RMS | Joint/product energy |
| --- | ---: | ---: | ---: |
| Zero | 0 | 0 | undefined |
| Ordinary | 0.03064272 | 0.03132857 | 1.04527 |
| Directional | 0.00231912 | 0.00256927 | 1.22736 |
| Swapped | 0.00358136 | 0.00404126 | 1.27332 |
| Directional SVD16 | 0.00232462 | 0.00246379 | 1.12332 |

The ordinary update is 13.21 times as large as the directional update on the product score reference. The product and joint energy intervals have no overlap for any of the four nonzero updates even though their query and contrast marginals are exactly identical. Both leads matter when matching how much a scoring function changes. This study measures updates on fit components in raw score units. The same-inventory reference is an empirical coupling and does not estimate another corpus's deployment changes.

A reciprocal query/key gauge preserves all original 23,588 numerical score bits in each arm. The directional Frobenius norm increases from 0.48947 to 57.508 while its product and joint energies are invariant by construction. The independent reconstruction checks nominal drift at the rounding scale and reports exact outward intervals in original coordinates. This distinguishes an observable magnitude from a coordinate-dependent matrix size. HiPerGator CPU job **53945072** completed the aggregate from the existing owner-local fit artifacts. [Actual fit-only receipt](receipts/e615-fit-reference.safe.json) · [Source archive](E615-stage-v1.tar.gz) · [Matched score-dose replay](../conditionalqa_matched_reference/RESULT.md)
