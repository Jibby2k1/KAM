# Shared raw reversal and complete evidence in five slots

The earlier exact shared full-matrix witness reversed every one of 772 frozen MASH-QA pairs using separate raw query scores. Only 136 of those pairs also had both entire annotated support sets in the top five. A second construction adds support–background constraints as a numerical proposal, then ranks every original candidate in exact dyadic arithmetic with the original tie policy.

| Construction using all target labels | Whole strict reversal | Both complete@5 | Both strict and complete@5 |
| --- | ---: | ---: | ---: |
| Original full witness | 772 | 136 | 136 |
| New full witness | **772** | **293** | **293** |
| Rank-at-most-64 diagnostic of the new witness | 697 | 117 | 115 |

Only **501** of the 772 pairs have at most five annotated supports for each question. The other 271 cannot be jointly complete in five slots under any ordering. The new full witness leaves **208** cardinality-eligible pairs unresolved. Putting every gold row strictly above all background is sufficient for complete@5 and stronger than needed. It holds in only 133 of the 293 eligible complete pairs, so using it as the exact evaluation would discard 160 successes. The witness uses all the target labels and changes the score matrix. This is a finite constructive result about compatible orderings on the original keys. [Exact aggregate and independent full-rank check](receipts/capacity.safe.json) · [Fixed search and verifier](E514_SOURCE.tar.gz) · [Original raw certificate](../mashqa_raw_joint_certificate/README.md)
