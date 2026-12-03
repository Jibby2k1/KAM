# IM-TQA Mandarin development · attaching the right table headers

The original Mandarin development qualification supplies 177 single-cell questions on 72 tables. The answer stays at its original physical cell and the query text stays fixed. Each arm ranks every original logical cell in the frozen bank, 4,433 candidate occurrences in all. The correct arm attaches the nearest publisher-annotated headers by field and role to eligible nonblank data cells. The reassignment arm preserves heading inventory, role and subtype within a table while changing the attachment. The renderer uses only table structure. The model and BM25 use the same three rendered banks.

**Strict both lanes** requires the answer score to be greater than every original same-row and same-column rival. Stable top one and complete@5 are measured on the full bank. With a single gold cell, completion is equivalent to cell recall at that budget.

| Frozen score and metric | Bare values | Correct attachment | Reassigned attachment |
| --- | ---: | ---: | ---: |
| Multilingual E5, strict both lanes | 17 | 151 | 7 |
| Multilingual E5, strict same-row lane | 46 | 153 | 14 |
| Multilingual E5, strict same-column lane | 67 | 163 | 35 |
| Multilingual E5, stable top one | 0 | 150 | 4 |
| Multilingual E5, complete@5 | 4 | 169 | 42 |
| BM25, strict both lanes | 1 | 141 | 1 |
| BM25, stable top one | 0 | 44 | 0 |
| BM25, complete@5 | 13 | 167 | 26 |

In equal-table units, the E5 both-lane contrast is **+80.63 [65.78, 89.86] percentage points** for correct versus reassigned and **+75.81 [66.24, 86.59]** for correct versus bare. BM25 gives **+78.13 [57.03, 90.11]** for correct versus reassigned. The intervals resample the 27 project-defined dependence components, with 20,000 paired draws. A sensitivity run resamples 72 tables. Reassignment changes the gold input and at least one rival in each lane on **174 questions spanning 70 tables**, above the 89-question and 36-table floors. Exact E5 input collisions between gold and rivals make strict both-lane retrieval impossible for **80 bare**, **zero correct** and **two reassigned** questions. The longest encoded input is 61 tokens, with no truncation. [Aggregate score and uncertainty receipt](grade.safe.json)

The direct cell-lookup result shows that both frozen retrieval methods use the correctly supplied lexical and structural cues. Contextual FEVEROUS asks two claims to order distinct evidence sets in opposite directions. There, restoring headings removes 11 input collisions, while frozen E5 has 14 strict reciprocal successes with correct attachment and 14 with reassignment. These are distinct evidence tasks. Autonomous header discovery, learning from deliberately changed comparisons and independent publisher-test transfer remain open at this checkpoint. [FEVEROUS comparison](../contextual_feverous_retrieval/RESULT.md)

The owner grading rerun reproduced SHA-256 `214b80e63bc3a2c9ab1c92ea22c00b14168f7d254e9bedbd561b89c8dbdd0aa2` byte for byte. This run used the official development source. The official train and test question files remained unopened for this run. The development selection and 27 project-dependence components differ from publisher layout groups. The two earlier source qualifications retain their original decisions. Public artifacts contain the protocol, source-only fixture, pinned model identifiers and aggregate receipts. [Prospective decision](PROSPECTIVE_E665.md) · [Original study](https://aclanthology.org/2023.acl-long.278/) · [Original data terms](https://github.com/SpursGoZmy/IM-TQA/blob/de356ea6777cb527d2a44444bf7b8cf77262a7ce/LICENSE)
