# Full-report next-token perplexity on GovReport

The full WikiText and sampled book tests found small live top-four effects and no fixed-memory KAM advantage over the matched dot residual. Test the same weights on long U.S. government reports from a separate domain. Use every one of the 200 distinct texts in the pinned LongBench release of GovReport. Discard the supplied summaries and formatting prompts for this language-modeling measurement. The authors' original task is summarization. Here the outcome is perplexity on the report text itself. Pretrained backbone exposure to these public documents is unknown. [GovReport paper](https://aclanthology.org/2021.naacl-main.112/) · [LongBench paper](https://aclanthology.org/2024.acl-long.172/) · [Previous full WikiText test](WIKITEXT_FULL_PERPLEXITY.md)

With the pinned Llama tokenizer, the frozen archive contains **2,047,873** scored targets. Context length spans **2,019 to 51,392** tokens per report, with median 8,677.5. Score every target after the first token in its own report with a 2,048-target stride and 4K or 8K context limit. Each window includes the predecessor of every scored target, and neither width reads across reports. Use untouched Llama, the matched three-seed residual KAM and dot pair, and the matched three-seed live soft-linear and top-four-linear adapters. Keep full Flash in the backbone. The live adapter uses the original explicit score definition at both widths. [Exactly-once target proof](PerplexityWindows.lean) · [Pinned checkpoint validation and scoring](../../scripts/eval_kam_govreport_perplexity.py)

Run a synthetic per-token loss check between fused cross-entropy and a separate log-sum-exp expression before evaluating the corpus. Keep vocabulary projection chunks to 256 tokens to limit peak allocation. Report corpus-wide PPL and paired report-bootstrap intervals, keeping the three fitted seeds paired. A practical 8K improvement requires at least **1% lower** perplexity versus each architecture's matched control, a paired upper bound below zero and a favorable change in at least two seeds. Summarize scored tokens per second and maximum allocated GPU memory on RTX PRO 6000 with the same exact evaluation logic. The GPU profile measures the benchmark reader with staged tokens, excluding model loading and corpus preparation. [HPG driver](../../slurm/govreport_perplexity.sbatch)

## Complete 200-report results

All 13 checkpoint jobs scored the same 2,047,873 targets at both contexts. The primary score is token-weighted perplexity, with matched checkpoint seeds held paired and reports resampled as units. [Full summary and profiles](../../results/general_benchmarks_evidence_loss/govreport-ppl-summary.json) · [Original GPU receipts](../../results/general_benchmarks_evidence_loss/govreport-ppl-outcomes.json.gz) · [HPG Slurm accounting](../../results/general_benchmarks_evidence_loss/govreport-ppl-scheduling.txt)

| Reader | 4K perplexity ↓ | 8K perplexity ↓ |
|---|---:|---:|
| Untouched Llama | 7.03563 | 6.85860 |
| Fixed-memory KAM | 6.25449 | **6.10117** |
| Matched dot | 6.28927 | 6.14033 |
| Live top-four linear | 6.27344 | **6.13190** |
| Matched live soft linear | 6.29032 | 6.14156 |

Fixed-memory KAM reduced perplexity by **0.553% [0.476%, 0.631%]** at 4K and **0.638% [0.566%, 0.711%]** at 8K compared with fixed dot. All three 8K seeds favored KAM. On complete WikiText-103 at 8K, the same KAM weights had **1.19% higher** perplexity than dot. The sign reversal covers these two native evaluation pipelines. WikiText scores a continuous stream at stride 1,024, and GovReport resets context at report boundaries and uses stride 2,048. Harmonize the scoring schedule before attributing the reversal solely to prose domain. [Complete WikiText comparison](WIKITEXT_FULL_PERPLEXITY.md#full-publisher-test-results)

Live top-four reduced perplexity by **0.268% [0.236%, 0.299%]** at 4K and **0.157% [0.120%, 0.193%]** at 8K. Two 8K seeds favored top-four and one favored soft. Both architecture contrasts missed the **1%** practical criterion. Untouched Llama scored **5,725 tokens/s** at 8K. Fixed KAM and dot processed roughly **5,637–5,719 tokens/s** at **15.97 GiB** allocated peak. The live arms processed **4,872–4,905 tokens/s** at **19.07 GiB** using the original explicit scoring. The results give similar fixed-adapter throughput at this width. The tested live top-four path applies a hard read within a dense computation.
