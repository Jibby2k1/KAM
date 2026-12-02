# SciQ lexical controls on full publisher validation

E291 compares two question-only lexical rankings with two diagnostics that see the full original publisher support. This is a separate development experiment. E286's semantic stop and E287's echo-free source stop stay in place.

| Visible input and rule | Answered | Correct / 1,000 | Correct among answered |
|---|---:|---:|---:|
| Question only, Jaccard | 80 | 32 | 40.00% |
| Question only, term overlap | 79 | 32 | 40.51% |
| Publisher support, unique literal choice | 750 | 749 | 99.87% |
| Publisher support, term overlap | 754 | 748 | 99.20% |

A full normalized displayed choice was present in 814 official validation supports, and the original choice was present in 813 of those. A unique literal choice appeared in 750, with one incorrect. All 64 cases with multiple mentions included the correct choice, but the unique literal rule abstained on each. Given support, the literal rule reached 74.9% across all 1,000 rows (descriptive component bootstrap 95% interval 72.2% to 77.7%) and 84.44% across 887 exact-clean support-present rows (82.07% to 86.81%). Full-source conditional correctness was 99.87% (99.59% to 100%). Question-only Jaccard and overlap tied on 920 and 921, respectively. Support overlap tied on 246. The conventional question-only panel kept all options, empty supports and ties, and counts abstentions in full-denominator accuracy.

The support-assisted figures quantify how strongly literal answer wording is exposed in these publisher paragraphs. The question-only methods use a different input scope. Any later standard comparison should preserve that distinction, and the present results do not estimate test or model performance.

## Reproduce with safe receipts

Use Python 3.11 and verify `E291_STAGE.sha256`. Re-run the generated fixture and the aggregate verification with the commands below. The generated fixture covers punctuation and line-break normalization, duplicate options, multiple mentions, strict ties, no-signal choices, and clustered bootstrap denominator arithmetic.

```sh
python3 -B fixture_e291.py | cmp - generated-regression-safe.json
python3 -B verify_aggregate_e291.py \
  --prediction-receipt predictions-receipt-safe.json \
  --aggregate aggregate-safe.json | cmp - verification-safe.json
```

The complete original-code replay is defined by `prepare_e291.py --help` and `grade_e291.py --help`. It requires the original archive and separately authorized local E270 role material, with the publisher's use terms. The only validation truth read in the registered analysis was an exact pre-existing validation scorer file joined after the model-free predictions were sealed. The previous answer-free test stem/support geometry enters only to recover the exact split component exclusions. No test choices, answers, models, or HPG transfer entered. Published artifacts contain no question, passage, options, answer, per-case prediction, private ID list, or authorization file. [Ai2 SciQ dataset](https://allenai.org/data/sciq) · [Author paper](https://aclanthology.org/W17-4413/)
