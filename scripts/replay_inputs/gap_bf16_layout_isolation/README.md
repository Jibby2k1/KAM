# Isolate GAP BF16 scoring by physical batch shape

Replay the exact original pretokenized GAP layout with the untouched checkpoint and one fixed KAM/dot pair. All **768** original view-score columns agree bitwise for each checkpoint before applying a factor. The experiment changes one factor at a time and does not open the source labels or directions.

| Changed factor | Views per checkpoint | Exact two-column matches, base / KAM / dot | Maximum classwise loss change, nats |
| --- | ---: | ---: | ---: |
| B8 to B1, keep the original first row | 95 | 27 / 28 / 41 | 0.213–0.237 |
| B8 to B16, append carrier duplicates | 760 | 261 / 254 / 335 | 0.242–0.250 |
| Rotate same peers within the original group | 768 | 768 / 768 / 768 | 0 |
| Full-only assembly at the original geometry | 768 | 768 / 768 / 768 | 0 |
| Promote a narrower view to its partner's bucket | 0 | — | — |

All B1 and B16 comparisons exceed **0.05 nats** maximum classwise NLL drift. The two original views always use the same width bucket, so this source supplies no eligible width promotions. Within-batch rotation keeps the same peer set. Regrouping across original batches is a separate intervention.

Skipping the unused auxiliary mask with the original full-only geometry saves **0.346% / 0.398% / 0.405%** paired median host time for untouched, KAM and dot. All are below the **5%** practical threshold despite exact scored-column parity and lower host p95. These data explain why a B8-native scheduling path merits testing and locate a shape-sensitive failure mode in the original fast path. [Serving result with changed physical cardinality](../gap_fixed_batch_serving/README.md) · [Exact binary loss and strict prediction margins](../gap_binary_fidelity_lean/README.md)

Original GPU 53759926_0 stopped after computation at strict JSON serialization of a NumPy boolean. Its two pending matched tasks were withdrawn. A separate source patch converts the identical timing metrics and gate to Python scalars and verifies both decision polarities in the generated serializer fixture. The three retry jobs **53760617_0–2** complete in **1:45–1:53**. CPU aggregation **53762398** completes in **0:03**. [Frozen factors](source/PROSPECTIVE_E236.md) · [Serialization repair](source/SERIALIZATION_REPAIR.md)

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` from this folder. Aggregate checks recompute gates and match exact native counts from sealed receipts. Reproducing full paired timing intervals requires the original protected measurements and backend.
