# Native transcript evidence under an equal token budget

The LongBench QMSum run controls transcript capacity and prefill. Its converted records have no exact join to the pinned source turn annotations. Use a separate frozen fixture drawn from the original QMSum training release. The LongBench authors report using only validation or test records for this task. Treat original annotated relevant-turn intervals as evaluation labels. Base Llama training exposure is unknown. [Original QMSum release](https://github.com/Yale-LILY/QMSum/tree/83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e/data/ALL/jsonl) · [LongBench source procedure](https://github.com/THUDM/LongBench/blob/main/LongBench/task.md#task-construction) · [All 200 converted cases](LONGBENCH_QMSUM.md)

Freeze 96 specific queries from intact transcripts that fit 4K–8K after reserving 512 generated tokens. Sample meetings first and add another question per eligible meeting only after taking one from each. Keep the fixed query and conversation framing. Compare untouched Flash on the full transcript with three alternatives, each preserving eight in-order 256-token transcript blocks separated by identical newline tokens. Head-tail uses four blocks from each end of the available full-block span. BM25 uses the same blocks and the visible query. The oracle selects the maximum count of annotated tokens at the same budget. All layouts share the same checkpoint, cached generation, outer prompt, decode limit, and accepted answer.

Score maximum publisher ROUGE-L, annotated token coverage, coverage of the complete witness, first-token time, full answer time and peak allocation. The primary lexical gate requires a **two-point** ROUGE-L improvement over head-tail with positive paired meeting-bootstrap lower bound. Require noninferiority to the intact reader within **1.5 points** and at least **35%** median paired first-token time savings with positive paired batch lower bound before recommending the compressed path. Use the annotated oracle only as a diagnostic separation of finding useful evidence from writing an answer. Approximate coverage by the midpoint of each transcript token's tokenizer offsets. Compare output quality on identical selected questions and account for clustering by original meeting.


The frozen packet contains all **31** eligible original meetings and 96 queries. The pre-score coverage audit recovered **32.53%** of annotated tokens for head-tail, **63.13%** for BM25, and **98.72%** for the same-budget oracle. This measures source turn coverage, with generated summaries evaluated separately after the synthetic pilot. [Top-set additive optimum](HardRead.lean)


## Held-out evidence and summary recovery

| Input layout | Gold token coverage | Complete gold coverage | ROUGE-L ↑ | First-token p50 | Completion p50 |
|---|---:|---:|---:|---:|---:|
| Intact transcript | 100.00% | 100.00% | 25.97 | 1,383 ms | 3,065 ms |
| Head-tail | 32.53% | 19.79% | 22.46 | 617 ms | 2,135 ms |
| BM25 | 63.13% | 27.08% | 25.95 | 616 ms | 2,263 ms |
| Annotated oracle | 98.72% | 90.62% | **28.05** | 613 ms | 2,313 ms |

At the same token budget, BM25 gained **3.49 ROUGE-L points [1.61, 5.42]** over head-tail, passing the matched-budget gate. Compared with intact transcripts, the change was **−0.03 [−1.97, 1.88]** points. The confidence limit missed the **−1.5** point noninferiority threshold. The oracle gained **2.11 [0.50, 3.76]** points over BM25 while preserving the same number of original tokens. This supports a remaining evidence-selection opportunity under that input budget. [All outcomes and paired intervals](../../results/general_benchmarks_evidence_loss/qmsum-annotated-summary.json)

The compressed reader saved **55.74% [45.22, 59.95]** on paired median first-token time and reduced median incremental peak allocation from **6.20 to 2.86 GiB**. Timed runs used already assembled prompts and include cache formation and the reader. The timing excludes CPU retrieval, template construction and tokenization. [Verified receipts](../../results/general_benchmarks_evidence_loss/qmsum-annotated-outcomes.json.gz) · [GPU schedule](../../results/general_benchmarks_evidence_loss/qmsum-annotated-scheduling.txt)
