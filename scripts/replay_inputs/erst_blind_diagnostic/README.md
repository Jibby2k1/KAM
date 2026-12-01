# Blinded eRST marker sensitivity diagnostic

A fixed language cue rule recovered three of 12 complete literal natural-order pairs, all in the condition family. The rule recovered nine of 24 source items across both complementary questions and both candidate layouts. It covered 11 source items and four complete pairs. Query-to-span BM25 abstained on every presentation. Each fixed native-order control answered all 96 presentations, recovered exactly half of the individual source items, and recovered zero complete opposite-order pairs. Native position controls use the scorer's document offsets and serve as oracle diagnostics.

| Relation | Literal marker rule fully correct / fully covered / total pairs | Maskable complete pairs |
| --- | ---: | ---: |
| Cause | 0 / 1 / 4 | 1 |
| Condition | 3 / 3 / 4 | 4 |
| Evidence | 0 / 0 / 4 | 0 |
| **All** | **3 / 4 / 12** | **5** |

The paired mask analysis compares the same sources before and after editing gold marker coordinates. Across 17 eligible source items, strict marker-rule correctness fell from 9/17 to 0/17, a difference of −52.94 percentage points. Full coverage fell from 11/17 to 2/17. Both source items still covered after masking were incorrect. Across the five complete masked natural-order pairs, pair correctness fell from 3/5 to 0/5 and pair coverage fell from 4/5 to 0/5. The marker rule was identical on all 28 presentations for the seven unchanged no-marker sources. The subset of matched complete masked pairs has no evidence pair.

The rules, their cue dictionaries and aggregate metrics were committed before blind prediction from the three reader files. The three score files were sealed before joining the separate answer key. The data reuse the source-qualified author training sample and all results are descriptive at this panel. The masked edits establish cue dependence for this exact rule and rendering. Semantic interpretation by a learned reader remains unmeasured. The earlier lexical-subtype check and the gold-coordinate materialization have separate immutable receipts. [eRST annotation source](https://aclanthology.org/2025.cl-1.3/), [author source licensing](https://gucorpling.org/gum/citations.html).

## Reproduce

Use Python 3.11. Start from the private reader and scorer files produced by the upstream packed fixture, keeping them outside any public tree. This package contains no raw predictions, text, or source IDs. The scored source panel should reproduce the exact aggregate receipt.

```sh
python -B predict.py --self-test
python -B evaluate.py --self-test
python -B predict.py --visible "$READER_PRIVATE/reader-visible.jsonl" \
  --masked "$READER_PRIVATE/reader-marker-masked.jsonl" \
  --identity "$READER_PRIVATE/reader-no-marker-identity.jsonl" \
  --preregistration preregistration.json --seal private-blind-replay
python -B evaluate.py --sealed private-blind-replay \
  --sealed-sha256 3211f9af98a9035b7d78353ea7f5e38cb7c27b71f6c5ff07f9bd9b0bf8058ec6 \
  --labels "$READER_PRIVATE/scorer-labels.jsonl" \
  --preregistration preregistration.json --out private-blind-replay/aggregate.json
cmp aggregate.json private-blind-replay/aggregate.json
```

The aggregate SHA-256 is `1be05153a71e7a150556111d59ed47baef73deca301f99348ba34f9809772361`.
