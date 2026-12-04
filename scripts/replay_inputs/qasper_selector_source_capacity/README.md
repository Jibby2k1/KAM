# QASPER source capacity for a new selector panel

The proposed source gate needs 24 calibration and 32 evaluation paper groups, each with two distinct irrelevant swap candidates. Existing aggregate metadata can rule out reusing the previously registered exact-edit eligibility. Its remaining capacity is at most **27 papers** at full width or **42** allowing the previous crops, below the minimum of **56**. Those bounds precede additional paper-family exclusions and the two-donor review. A new length-tolerance or context rule requires its own source qualification. [Aggregate receipt](../../../results/general_benchmarks_evidence_loss/qasper-selector-source-capacity.json)

| Publisher split | Full-width cap | Including crops cap |
| --- | ---: | ---: |
| Development | 7 | 8 |
| Train | 20 | 34 |
| Test | 0 | 0 |
| Total | 27 | 42 |

The bound subtracts known selected paired papers from the earlier per-source eligibility census. Sum the residual stratum limits to get a conservative upper bound. The same paper can appear in more than one width stratum, and other already used papers can be eligible for edits under a different question. The source census gives zero residual native-null candidates on its registered rule.

Six publicly identifiable phases contain 968 distinct articles, with zero overlaps by paper ID, question ID, normalized question fingerprint or input fingerprint. Two layout derivatives are subsets of the open-answer evaluation, and three cache derivatives are subsets of the sufficiency panel. The sufficiency receipt records 1,099 prior paper exclusions in its earlier source registry and 264 additional selected articles. These counts describe registered source history. Any new full lineage audit would need a blocked historical registry and paper-family deduplication before selection. [Prior source census](../../../docs/research/QASPER_EVIDENCE_SUFFICIENCY.md), [open-answer source screening](../../../docs/research/QASPER_OPEN_ANSWER_WINDOW.md)

The original eight-paper open-answer development pilot can also be reserved exactly. The archived outcome bundle stores the original manifest as an embedded text record. Its SHA-256 matches the published original `fb917a30b888e51314a26c9ff015e908409287d44599e17cc49bad134c9eb7b3`. The eight `cases.dev` records share zero paper IDs, question IDs or input fingerprints with the 968 public records above, giving **976** distinct records on those three keys. A new source census can recover their title, body and normalized-question keys by joining to the pinned publisher development member. [Original manifest in the archived bundle](../../../results/general_benchmarks_evidence_loss/qasper-open-outcomes.json.gz) · [Published digest](../../../results/general_benchmarks_evidence_loss/qasper-open-summary.json)

The package includes only aggregate counts, artifact commitments and deterministic verification code. The default verifier reads the aggregate receipt. The optional replay recomputes it from existing checked-in metadata manifests. Experiment preparation, new source selection, and inference are separate actions.

```sh
python3 -B scripts/replay_inputs/qasper_selector_source_capacity/verify_receipt.py
python3 -B scripts/replay_inputs/qasper_selector_source_capacity/verify_receipt.py --recompute
```
