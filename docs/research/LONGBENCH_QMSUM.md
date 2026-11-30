# Longer generation on LongBench QMSum

The MultiFieldQA-en narrow attention window saved first-token time and lost 7.51 points of answer F1. QMSum tests query-based meeting summarization, with longer model outputs and different evidence structure. Use all **200** released LongBench questions and report the publisher's ROUGE-L, averaged over questions. Preserve complete transcripts whenever their chat-serialized prompts plus the publisher's **512-token** reserve fit 8K. For oversize examples, remove a single midpoint interval from the transcript tokens and always preserve the full query, conversation framing, and both transcript ends. Every reader sees the same retained tokens. Report truncated and complete transcripts separately. [MultiFieldQA result](LONGBENCH_MULTIFIELDQA.md#native-answer-results) · [LongBench dataset](https://huggingface.co/datasets/zai-org/LongBench/tree/c2a61c1560e7334323d4fa55f17962a1319210ee) · [QMSum task and source annotations](https://aclanthology.org/2021.naacl-main.472/)

Use the three frozen answer adapters and the matched cached decoder. Compare protected prefill, eight dense prompt queries, 256 dense prompt queries, and full Flash prefill. Use a fixed untouched Llama reader with the same full Flash implementation and greedy budget to estimate the separate effect of adaptation. All runs use the same batches, capacity, and publisher prompt. Time to first token includes prefill and cache creation. Measure completion time, peak memory, and fraction reaching the cap. One synthetic pilot checks all active query bounds and exact first-logit parity with same-shape uncached Flash before any test scores.

The primary comparison is 256 dense prompt queries versus adapted full Flash. Test noninferiority within **1.5 ROUGE-L points** using a paired meeting-bootstrap lower 95% bound on both the full set and the untruncated group. Require a **5%** median paired first-token saving with positive lower 95% batch-bootstrap bound at the 8K physical bucket. Keep the decoder, checkpoint, and reference normalizer fixed. Treat the untouched reference and the narrower policies as diagnostics. Central transcript removal is a controlled capacity condition and can remove evidence needed by the original question.


The frozen cohort contains 28 untruncated questions from six meetings and 172 truncated questions. The complete-group comparison has few independent meeting clusters. The source and the LongBench records supplied zero exact joins by normalized query and reference against the pinned standalone QMSum test release, so the present evaluation assigns no original turn annotations to these transformed records.


## Native query summarization results

| Prefill policy | ROUGE-L, all 200 | ROUGE-L, original 28 | ROUGE-L, truncated 172 | 8K first token p50 | 8K completion p50 |
|---|---:|---:|---:|---:|---:|
| Protected | 20.06 | 19.85 | 20.09 | 1,601 ms | 2,869 ms |
| Eight dense queries | 20.39 | 21.27 | 20.24 | 1,611 ms | 2,876 ms |
| 256 dense queries | 22.40 | 22.38 | 22.40 | 1,621 ms | 3,010 ms |
| Adapted full Flash | **23.39** | **23.75** | **23.34** | 1,764 ms | 3,084 ms |
| Untouched full Flash | 22.82 | 23.47 | 22.72 | 1,744 ms | 3,726 ms |

The 256-query reader trailed adapted Flash by **1.00 ROUGE-L point [0.43, 1.58]** overall and **1.37 [−0.21, 2.88]** on the untruncated subset. All three seeds trailed on both populations. The lower confidence limits missed the 1.5-point tolerance. The timing gate passed with **8.14% [8.10, 8.19]** paired median first-token savings in the 8K bucket. Median incremental peak allocation was tied at about **7.65 GiB** among adapted arms. Adapted full Flash led untouched by **0.57 ROUGE-L point** on this panel. Preserving transcript evidence remains a separate experimental question because 172 inputs were shortened identically for every arm and original turn annotations did not align. [Complete scores and timings](../../results/general_benchmarks_evidence_loss/longbench-qmsum-summary.json) · [Frozen manifests and receipts](../../results/general_benchmarks_evidence_loss/longbench-qmsum-outcomes.json.gz) · [Scheduler record](../../results/general_benchmarks_evidence_loss/longbench-qmsum-scheduling.txt) · [Separate annotated study](QMSUM_ANNOTATED_EVIDENCE_BUDGET.md)
