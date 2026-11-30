# Matched Llama 3 adapters on LongBench v2 at 8K

Evaluate all 503 publisher questions with direct four-choice scoring and a common 8,192-token budget. Keep the native question and answer texts in all six domains. Use the same three paired KL 0.5 KAM and dot residual checkpoints as the classic model scorecard and the untouched Llama 3 8B Instruct reference. Keep full Flash attention in the backbone. The result measures the three systems with a common fixed context budget. The publisher corpus has substantially longer documents, and the directly scored labels differ from the publisher's free-generation extraction. Possible pretrained exposure remains unknown. [Publisher paper](https://aclanthology.org/2025.acl-long.183/) · [Pinned publisher data](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9) · [Matched model weights](MATH_KL_TRANSFER.md)

Use a fixed question trailer and retain the first and last available context tokens equally when the document exceeds the budget. Put one punctuation-delimited omission marker between the two pieces. Use the same context slice for the four option rotations within each question. Compare with a question-only condition that retains the question and four options exactly but withholds the source. Separate the context-availability effect from genuine long-context ability because the supplied context discards interior material. Report exactly how much source fits, score by official domain, difficulty and length, and bootstrap exact shared-source groups. Preserve all 503 questions. Keep the publisher label even if choices have identical text, and report the four-distinct-choice subset separately. Count exact score ties as misses.

The primary outcome is rotation-pooled accuracy with the capped document. The prespecified superiority gate requires **+2 points** for KAM against dot, a paired 95% lower bound above zero and a favorable effect in at least two matched seeds. Report per-order, strict four-order accuracy and gold NLL as secondary. Separately report pooled accuracy improvement from the capped context over the question-only control. Report median synchronized batch time, throughput and peak allocated CUDA memory for RTX PRO 6000. Time excludes download, scoring prompt construction and model loading. This is a held-out inference comparison. No fitting or option-specific calibration uses LongBench v2.

## Complete fixed-budget results

The RTX comparison scored all **503** questions across **462 exact source groups**. No source fit completely at 8K, and the median share of original source tokens retained was **8.12%**. The panel includes one publisher question with repeated choice text. Excluding it gives nearly the same paired result. [All measured strata and GPU profiles](../../results/general_benchmarks_evidence_loss/longbench-v2-matched-summary.json) · [Numeric score receipts and frozen input identities](../../results/general_benchmarks_evidence_loss/longbench-v2-matched-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/longbench-v2-matched-scheduling.txt)

| Checkpoint | Original order, capped context | Rotation-pooled, capped context | Strict in all four orders | Rotation-pooled, question only |
|---|---:|---:|---:|---:|
| Untouched Llama | 26.64% | **32.21%** | 5.37% | 29.03% |
| KAM | 26.44% | 30.35% | 5.23% | 30.48% |
| Dot | 26.71% | 30.75% | 4.90% | 28.23% |

The primary matched KAM-minus-dot difference was **−0.40 [−2.26, 1.44] points** and missed the two-point gate. The three seed differences were **−0.60, −0.40 and −0.20 points**. The full 502-case distinct-option subset gave **−0.40 [−2.29, 1.43] points**. Supplying the head-and-tail context changed pooled accuracy by **−0.13 [−4.16, 3.95]** points for KAM, **+2.52 [−1.35, 6.41]** for dot, and **+3.18 [−0.81, 7.36]** for untouched Llama. The sizeable clipping leaves the usable evidence in these windows unobserved.

| Publisher domain | Questions | Untouched Llama | KAM | Dot |
|---|---:|---:|---:|---:|
| Single-document QA | 175 | 34.86% | 34.86% | 35.81% |
| Multi-document QA | 125 | 32.00% | 30.67% | 29.87% |
| Long in-context learning | 81 | 29.63% | 28.40% | 27.98% |
| Code repository understanding | 50 | 26.00% | 20.00% | 20.67% |
| Long dialogue history understanding | 39 | 35.90% | 31.62% | 36.75% |
| Long structured data understanding | 33 | 30.30% | 24.24% | 22.22% |

Domain strata are descriptive. Pooled four-choice NLL was 1.929 for untouched Llama, 1.799 for KAM and 1.689 for dot under capped context. The results use a fixed letter-logit scoring rule under strong source clipping. Compare a query-dependent evidence budget with the same head-and-tail budgets before drawing broader conclusions about readers on this dataset.
