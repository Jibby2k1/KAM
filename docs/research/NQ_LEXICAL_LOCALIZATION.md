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
