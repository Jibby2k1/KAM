# The strict SemEval source screen admits five pairs

The official test release provides at most **four Cause–Effect pairs** and **one Component–Whole pair** under the frozen independence and matching rules. Both fall below the **12-per-relation** feasibility floor. The source closes before reader evaluation. [Frozen capacity rules](PROTOCOL.md) · [Exact aggregate](capacity.safe.json)

| Relation | Official test rows | Rows linked to training by the registered rules | Eligible opposite-direction counts | Maximum matched pairs |
| --- | ---: | ---: | ---: | ---: |
| Cause–Effect | 328 | 310 | 9 / 9 | 4 |
| Component–Whole | 312 | 305 | 1 / 5 | 1 |

One remaining Component–Whole row belongs to a held-only component with mixed relations. Every intact tagged sentence and ID matched both official file views, and the full directed label reduced exactly to the publisher’s undirected key. Across all relations, the component rule connects **2,599 of 2,717** test rows to training. This includes indirect links via shared normalized marked nominals and near-duplicate patterns. The largest component spans 9,987 rows from both splits. The result measures capacity under this conservative pairing rule. The link counts alone cannot establish that individual test sentences duplicate training sentences or were seen by a particular model. [Original dataset and annotation design](https://aclanthology.org/S10-1006/)

Two independent hash-seed runs returned byte-identical aggregates. An independent full multiset-bigram implementation found the same 23 near-duplicate edges, and independent vertex-cover certificates proved both matching ceilings. The FewRel row projection was unavailable to this census. Including further reservations could only lower these ceilings. No reader or new model was evaluated, and the report contains no held cases or labels.

With the exact archive and NetworkX 3.6.1 available, run the constructed fixture and the owner source census below. The resulting safe SHA-256 is `2c16f98cdd5d410e73f462c26e607a74b206a465cddbaae15a341a02e4747ad7`.

```sh
python -B fixture_crossed_capacity.py
python -B crossed_capacity.py --archive "$ARCHIVE" --out replay.safe.json
cmp capacity.safe.json replay.safe.json
```
