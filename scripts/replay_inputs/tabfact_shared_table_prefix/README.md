# Shared TabFact table prefill on HPG

The untouched registered Llama 3 8B Instruct BF16 path reused the shared table prefix across original B4/B2 claim groups. Among 48 independent held tables, this reduced synchronized per-table prefill time by **42.30% [36.80%, 44.00%]** relative to recomputing the identical cut for every group. All **6,096** measured A/B logit values agreed bit for bit, with zero individual-view or pooled decision/tie changes. Peak incremental tensor allocation was identical in the paired primary comparison. [Design](DESIGN.md) · [Numerical and timing receipt](receipts/summary.json)

| Path | Median synchronized time per table | Median incremental peak |
| --- | ---: | ---: |
| Ordinary full B4/B2 | 408.72 ms | 213.38 MiB |
| Longest common prefix per batch | 246.60 ms | 334.61 MiB |
| Same table cut recomputed per batch | 245.19 ms | 334.26 MiB |
| Prefix computed once per table | 141.72 ms | 334.26 MiB |

The percentages use medians of paired ratios, with a bootstrap resampling whole tables. Relative to longest per-batch prefix reuse, the table cache reduced time by **42.29% [37.26%, 44.61%]** at the same paired median incremental peak. That changed **16/1,524** pooled sign-or-tie outcomes and **1,176/6,096** raw values across four repeats. Relative to ordinary full prefill, it reduced time by **65.80% [63.43%, 70.22%]**, increased paired median incremental peak by **53.17% [52.44%, 54.31%]**, and changed **92/1,524** pooled sign-or-tie outcomes and **3,468/6,096** raw values. Both alternate comparisons change execution shape. Their timing alone cannot support a full-path parity claim.

The 48 tables had 381 claims and two mirrored label-order prompts per claim. One warm and four balanced measured repeats produced 3,048 held views. Timings start from frozen tokenized inputs and include prefix discovery, branch construction, data movement, suffix compute, and return of the A/B logits to CPU. The branch uses read-only zero-stride prefix views and the pinned Transformers update materializes the extended cache with concatenation. The study used no labels or accuracy scores. [Configuration](source/protocol.json) · [Source geometry](source/geometry-aggregate.json)

HPG job **53727035** stopped during commissioning with a lookup of the wrong configuration key. The retry changed the key only. GPU job **53727553** completed in **5 min 20 s** with one Joel RTX PRO 6000 GPU. A scalar regrade on HPG authenticated the private raw files, recomputed all compared sign/tie counts, extrema and paired central timings without the measurement runner, and returned only its aggregate receipt. [Job accounting](receipts/accounting.txt) · [Key repair](source/commissioning-key-repair.diff) · [Independent regrade](receipts/completion-audit.json)

Run `python3 -B verify_public.py` to verify source and aggregate receipts. The [TabFact source bundle](../tabfact_standard_benchmark/README.md) supplies the exact tokenizer rendering and registered checkpoint helpers. The stage manifest pins the blinded inputs. The package contains no private prompts, checkpoint files, logits, or annotations.
