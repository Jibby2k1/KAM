# E203 · Isolate publication cutoff and row choice

The diagnostic reuses the 96 E197 development cases and unchanged frozen logits. Its independent reduction reproduces the original exact counts. Each two-choice filter keeps either the exact edition eligible at the cutoff or the exact target row. A separate filter keeps the opposite edition and a fully typed reference keeps a single option.

| Available choice set | Pooled joint over 192 cutoffs | Joint exact in all four views |
| --- | ---: | ---: |
| All four choices | 88 (45.83%) | 0/96 |
| Eligible edition, both rows | 182 (94.79%) | 70/96 |
| Target row, both editions | 91 (47.40%) | 0/96 |
| Opposite edition, both rows | 0 (0.00%) | 0/96 |
| Eligible edition and exact row | 192 (100.00%) | 96/96 |

The eligible-edition gain is **48.96** points. The range on omitting any one industry parent is **48.21 to 49.44** points. Its joint count is **95/96** for current changed rows and **87/96** for mature rows. The wrong edition still gives **87/96** correct mature numbers. The filter supplies verified edition eligibility at the output. This retrospective test isolates the difficulty in the original choice on these data. It leaves the E197 held gate and source boundaries in place. No new reader or prompt is fit. [Aggregate, exact role provenance, and counts by cutoff](receipts/aggregate.json) · [Original dev-only study](../fed_g17_reader_development/README.md)

CPU job **53746796** completes in **0:05**. The source wrapper checks its own [locked protocol](source/PROTOCOL.md) and exact historical source hashes before opening any model score and labels.
