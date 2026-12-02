# Standard SciFact abstract and sentence metrics

On the full **300** publisher-labeled development claims, hold the historical fused top-four pool and the matched readers' pooled stance decisions fixed. Each trial shares an inference-visible selector for the three original rationale sentences. The BM25 selector uses only the claim, candidate sentences and unlabeled corpus frequencies. It sees no predicted stance logits and no answer or rationale labels. The original public stance archive and document index make this a historical development comparison. [Prior benchmark](../../../docs/research/SCIFACT_VERIFICATION.md) · [Original SciFact paper](https://aclanthology.org/2020.emnlp-main.609/)

| Reader with shared BM25 | Abstract label P / R / F1 | Abstract label and rationale P / R / F1 | Sentence selection P / R / F1 | Sentence selection and label P / R / F1 |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 34.82 / 52.15 / 41.76 | 27.16 / 40.67 / 32.57 | 14.91 / 38.25 / 21.46 | 10.86 / 27.87 / 15.63 |
| KAM | 32.46 / 54.86 / 40.78 | 25.38 / 42.90 / 31.88 | 14.28 / 41.35 / 21.22 | 10.16 / 29.42 / 15.10 |
| Dot | 32.69 / 53.91 / 40.69 | 25.62 / 42.26 / 31.90 | 14.34 / 40.53 / 21.18 | 10.28 / 29.05 / 15.19 |

KAM and dot values average the three paired checkpoints. The primary sentence-plus-label contrast is **−0.087 F1 points [−0.835, +0.762]** with paired seed and exact source-component resampling. The fixed first-three control gives **4.75 / 4.44 / 4.43** sentence-plus-label F1 for untouched, KAM and dot. The shared selector thus changes the metric much more than the matched architecture difference in this scored scope. BM25 median/p95 selector times are **0.226/0.467 ms** per claim on the local CPU, after a **0.262 s** index preparation over **45,952** sentences. The GPU stance scores are inherited and the CPU clock covers only the sentence selection.

All 168 independent metrics agree with the author grader within **5.6 × 10⁻¹⁷**. Every archived label-only F1 is reproduced. A complete second run reproduces the prediction commitments, counts, quality and resampling outcomes exactly, with separately measured timing. In the official abstract score, label and one complete gold alternative are required within the first three returned sentences. Sentence selection counts a sentence only in a fully predicted gold alternative. Label correctness is a separate condition. [Author scoring code and definitions](https://github.com/allenai/scifact/blob/68b98a56d93e0f9da0d2aab4e6c3294699a0f72e/doc/evaluation.md)

Use Python 3.11 with NumPy and pandas. Obtain the author corpus archive and the exact source revision `68b98a56d93e0f9da0d2aab4e6c3294699a0f72e`, plus the existing [stance outputs](../../../results/general_benchmarks_evidence_loss/scifact-stance-outcomes.json.gz) and [stance summary](../../../results/general_benchmarks_evidence_loss/scifact-stance-summary.json). The scorer checks each source before use. Set `PUBLISHER` to the author repository checkout, `SOURCE` to the publisher archive, `OUTCOMES` and `SUMMARY` to the two signed historical files, `PRIVATE_WORK` to a fresh owner-local work path and `AGGREGATE` to a fresh safe output path.

```sh
python3 -B fixture_e304.py --publisher "$PUBLISHER" | cmp - generated-fixture.json
python3 -B score_e304.py --publisher "$PUBLISHER" --source "$SOURCE" \
  --outcomes "$OUTCOMES" --summary "$SUMMARY" --work "$PRIVATE_WORK" --output "$AGGREGATE"
```

Replays include clocks, so compare all other receipt fields to the archived aggregate for exactness. Publisher claims and annotations are CC BY 4.0 and S2ORC abstracts ODC By 1.0. All contents in this package are source and safe aggregates. [Prospective protocol](PROSPECTIVE_E304.md) · [Original aggregate](native-aggregate-safe.json) · [Repeat aggregate](native-aggregate-repeat-safe.json) · [Checksums](SHA256SUMS) · [Publisher license](https://github.com/allenai/scifact/blob/68b98a56d93e0f9da0d2aab4e6c3294699a0f72e/LICENSE.md)
