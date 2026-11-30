# Question-only evidence localization on full Natural Questions articles

The witness relocation experiment uses gold annotations to choose the moved block. This CPU development check asks whether a simple inference-visible lexical score can find short answer-bearing regions before any GPU layout comparison. Use the same 48 already frozen relocation articles in their original token order, and estimate IDF without labels from the separate 144 calibration articles. [Frozen articles](NQ_WITNESS_RELOCATION.md) · [Calibration window vocabulary](NQ_FULL_CONTEXT_ANSWERABILITY.md#lexical-control)

Rank body windows of 128, 256, and 512 model tokens using question BM25 term weights, half-window stride, and a final full window. Break ties toward the earlier position. For each width report whether the selected window contains at least one accepted normalized answer string, contains the full annotated long answer, and covers at least half of the witness token span. Compare matched uniform-window expectation and a feasible candidate oracle. The normalized answer and witness are used only for scoring. Report measured single-thread selection time including token decoding and text normalization, excluding the preexisting model tokenizer step and post hoc grading. Windows can contain an accepted string without enough surrounding reasoning to answer the question.

For a later independent comparison, provisionally choose the smallest window with at least 60% accepted-answer string coverage, an absolute gain of at least 20 points over uniform selection, a paired 95% interval excluding zero, and median selection below 50 ms. Use fresh article titles, questions and input hashes. A GPU test would move the selected contiguous slice to the article tail, retain every prompt token, and compare strict answer EM, token F1, false abstention, and end-to-end time with the original layout using the same reader and frozen checkpoints. The development check supplies localization evidence only. [CPU runner](../../scripts/analyze_kam_nq_lexical_localization.py)

## Development results

The 512-token window was the only size to pass the selection rule. It contained an accepted answer string on 33 of 48 articles, a gain of 33.54 points [20.60, 45.72] over the expected uniform choice. It covered the entire annotated witness on 19 of 48. The feasible 512-token candidate oracle covered the complete witness on 43 of 48. The median single-thread retrieval time was 1.5 ms and p95 was 2.6 ms on the workstation. [Case-level localization and timing](../../results/general_benchmarks_evidence_loss/nq-lexical-localization-summary.json)

| Window | Selected answer string | Uniform answer string | Entire witness selected | At least half selected |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 43.75% | 15.08% | 12.50% | 25.00% |
| 256 | 58.33% | 23.18% | 22.92% | 39.58% |
| 512 | 68.75% | 35.21% | 39.58% | 45.83% |

## Independent blind relocation

Freeze the 512-token rule with its calibration IDF. Sample up to 24 new articles in each 2K–4K and 4K–8K band, with at least 16 per band. Exclude articles, questions, raw token hashes, and identifiers from all preceding Natural Questions studies and known adaptation material. Decide eligibility and sampling before computing any retrieval score. Compare 32-query Flash on the original article, a blindly chosen window moved to the tail, and a uniform hash-chosen window moved to the tail. Use full Flash on the original layout as an additional reference. Every layout keeps the exact token multiset and leaves the title, question and outside chat template fixed. The uniform arm controls the act of moving a same-size chunk. It can land on evidence by chance.

The primary improvement requires at least five supported F1 points above original-layout 32-query Flash and a paired article-bootstrap lower bound above zero. Report the same comparison against uniform relocation and the false-abstention change separately. Use the same three frozen QASPER checkpoints and the 24-token cap. Report the publisher's normalized answer F1 and EM. Count the inference-visible route computation in end-to-end latency. Report whether the retrieval selected a complete witness and the corresponding generation effect descriptively after scoring. [Prior oracle layout protocol](NQ_WITNESS_RELOCATION.md)

The confirmed input commitment contains 48 articles, 24 per length band, drawn independently from publisher development shards 0, 1 and 3. Preserve the rank, then the placement order, without updating lexical weights on these articles. The runner measures native model service time including lexical selection for the routed arm. [Input commitments](../../results/general_benchmarks_evidence_loss/nq-blind-manifest.json) · [Fixture and IDF builder](../../scripts/prepare_kam_nq_blind_relocation.py) · [Matched GPU runner](../../scripts/eval_kam_nq_blind_relocation.py)

### HiPerGator blind relocation results

The blind move met its primary gate. It improved F1 by **6.66 points [1.16, 12.66]** over the original-layout 32-query reader and by **5.86 points [0.72, 11.47]** over full Flash on the original article. The gain over the uniform move was **5.11 points [−0.53, 11.24]**. The article bootstrap pairs all three frozen checkpoints. [Paired results](../../results/general_benchmarks_evidence_loss/nq-blind-relocation-summary.json) · [Original GPU receipts](../../results/general_benchmarks_evidence_loss/nq-blind-relocation-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/blind-and-cache-hpg-accounting.txt)

| Layout and reader | Supported F1 | Supported EM | False abstention | First decision p50 | Generation p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, tail 32 | 61.04 | 44.44% | 18.75% | 907.6 ms | 6.40 / 26.97 s |
| Blind BM25 move, tail 32 | **67.70** | **54.86%** | **15.28%** | 917.3 ms | 6.45 / 24.52 s |
| Uniform move, tail 32 | 62.59 | 47.22% | 16.67% | 908.8 ms | 6.52 / 24.36 s |
| Original, full Flash | 61.84 | 45.83% | 19.44% | 950.9 ms | 6.65 / 26.59 s |

BM25 found an accepted answer string on **31/48** articles and the complete witness on **21/48**, versus **20/48** and **1/48** for the fixed uniform control. Its median timed CPU selection and relocation cost was **10.2 ms per four requests**, included in both BM25 timing columns. This test supports a benefit of the selected layout relative to the original layout. The comparison with uniform relocation still leaves uncertainty about how much of that gain comes from the lexical scoring itself. All articles had an annotated answer, so the experiment estimates false abstention on supported prompts.

## Replication with native unanswerable questions

Apply the same frozen 512-token selection and placement to 64 different supported articles and 64 native unanswerable articles. They come from the separate full-context test, with support and native-null lengths matched within 32 tokens. Reconstruct each original prompt and verify both its token and normalized question digests. The experiment keeps the same four reader controls. The primary supported F1 gate is the same as the initial test. The native guardrail requires a mean loss no greater than two points and a lower confidence bound no worse than a five-point loss. [Frozen inputs](../../results/general_benchmarks_evidence_loss/nq-native-layout-manifest.json)

| Reader and layout | Supported F1 | Supported EM | Native abstention | Supported false abstention | Generation p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original tail 32 | 67.23 | 60.94% | 62.50% | 12.50% | 6.58 / 32.59 s |
| Blind BM25 move, tail 32 | 66.03 | 59.90% | 61.98% | 11.98% | 6.45 / 34.45 s |
| Uniform move, tail 32 | 65.97 | 58.85% | 66.67% | 13.02% | 6.42 / 34.43 s |
| Original full Flash | 72.14 | 65.63% | 68.23% | 11.98% | 7.11 / 37.51 s |

Blind relocation changed supported F1 by **−1.20 points [−7.97, 5.90]** and native abstention by **−0.52 points [−6.77, 5.73]** versus original tail 32. Both gates missed. The estimate versus the uniform move was **+0.07 F1 points [−7.46, 7.60]**. The route and move took **12.7 ms** median per four inputs, included in the BM25 timing. [Paired outcomes](../../results/general_benchmarks_evidence_loss/nq-native-layout-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/nq-native-layout-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/native-layout-drift-hpg-accounting.txt)

With both cohorts weighted equally over the 2K–4K and 4K–8K bands, the BM25 effect versus the original layout changed from **+6.66 to −2.19** F1 points. The cohort contrast was **−8.85 points [−16.83, −1.12]** with independent article resampling and fixed paired checkpoints. Against uniform relocation the standardized difference was **−4.37 points [−13.98, 5.37]**. BM25 answer-string coverage within the depth bands fell from **75.0% and 54.2%** to **56.3% and 47.9%**. This observational breakdown makes a difference in length mixture alone an insufficient explanation of the estimated shift.

A retrospective rule kept all original abstentions and otherwise used the relocated response. The rule preserves every correct original abstention by construction. It reduced the estimated supported-only F1 gain from +6.66 to **+0.78** points and yielded **−3.46** on the matched native cohort. Running the guarded policy live would need both original and relocated decisions for cases that proceed. [Exact rejection guard](AbstentionFrontier.lean) · [Depth standardization and guard replay](../../results/general_benchmarks_evidence_loss/nq-layout-cohort-shift.json) · [Reproduction](../../scripts/analyze_kam_nq_layout_cohort_shift.py)
