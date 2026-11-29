# Which attention heads retain the same evidence after adding a long prefix?

Use the exact matched annotated MuSiQue prompts with and without 7,168 earlier active reference tokens. Select 32 two-hop and 32 three-hop intact cases by a fixed hash of the IDs, without any answer or reader outcome entering selection. Verify the original candidate section against the frozen BPE buffer and identify source passage spans from tokenizer offsets. Shift those spans using the exactly audited insertion. Use all three frozen balanced-generation checkpoints under Flash and protected attention. [Fixed evidence input and generation comparison](COMPACT_WIDTH_PADDING.md)

At the first response query in all 32 layers, compute a full causal normalized dot-product row from the execution's projected query and keys. Sum the resulting probability over earlier bridges, the terminal passage, all annotated supports, all candidates and the added reference prefix. For the protected path, intersect each group with the actual selected block mask before summing the same probability values. Report the resulting retained fraction as a ratio of sums. The FP32 replay uses BF16 tensors from that path. Original Flash probability and the dense replay of protected projections characterize different model states. Protected retention is measured against its own projections so it isolates the shortlist mask for the recorded query. Require exact first-step output-logit equality between instrumentation and the unmodified reader before opening each run.

The analysis is descriptive. It separates routing loss from mass already redirected under the dense reference and measures how concentrated the effect is by layer and head. It gives no direct measure of which values the final prediction uses. Retain only IDs and numeric support masks, head means and per-case layer means. [CPU attribution fixture](../../scripts/audit_kam_native_displayed_witnesses.py) · [GPU capture](../../scripts/eval_kam_compact_prefix_mass.py)

HPG CPU job 53325034 verified 64 disjoint intact input rows with the pinned tokenizer and frozen input hashes. It reproduced each exact candidate buffer before recording its support-span offsets. [Frozen trace audit](../../results/general_benchmarks_evidence_loss/compact-prefix-mass-targets.json)

## Precision-corrected HPG trace

The six initial probes confirmed unchanged model logits and exposed BF16 autocasting inside the reference-mass calculation. Their two averaging orders differed by up to 0.000336 in probability units. The completed repeat excluded autocast and TF32 for the diagnostic dot products and aggregations, while the model itself kept its BF16 execution. All six runs matched 513,024 instrumentation-on and instrumentation-off first-step logits at each width. [Excluded precision-probe hashes](../../results/general_benchmarks_evidence_loss/compact-prefix-mass-precision-provenance.json)

| Reader and width | Dense reference support mass | Dense reference support mass retained | Share of support mass retained | Dense reference mass on added tokens |
| --- | ---: | ---: | ---: | ---: |
| Protected 1K | 11.36% | 8.72% | 76.73% | 0.00% |
| Protected 8K | 6.73% | 4.39% | 65.16% | 24.58% |
| Flash 1K | 10.50% | 10.50% | 100.00% | 0.00% |
| Flash 8K | 8.58% | 8.58% | 100.00% | 9.81% |

The same protected reader's first-response full-row support mass fell **4.63 points [4.10, 5.18]** before applying its actual set mask. The retained mass fell **4.33 points [3.95, 4.71]**, with 0.30 points less absolute mass removed by the mask after padding. The share of its already smaller support mass that survived also fell. This arithmetic identifies the largest part of the retained-mass change in the dense reference on the protected execution's projected states. It does not attribute a causal effect to those probabilities or claim that renormalized protected weights have the same absolute values. Flash's dense support mass fell **1.92 points [1.55, 2.30]**. [All 32 layers, heads and paired effects](../../results/general_benchmarks_evidence_loss/compact-prefix-mass-summary.json) · [FP32 numeric receipts](../../results/general_benchmarks_evidence_loss/compact-prefix-mass-outcomes.json.gz) · [Reader capture and verification](../../scripts/summarize_kam_compact_prefix_mass.py)

![Layerwise and headwise protected readout probability changes after adding the same long prefix](../../results/general_benchmarks_evidence_loss/compact-prefix-mass.png)

[Reproduce the attribution figure](../../scripts/plot_kam_compact_prefix_mass.py)

## Normalization and redistribution

The added tokens and the original prompt form disjoint exact token sets at the response query. For each query and layer, average the 32 heads' probabilities, then divide the 8K support mass by the probability on all original tokens. This gives the support mass within the old token set. The difference from the 1K support mass measures redistribution within that set. The remaining difference to the observed 8K mass measures the extra-key contribution to normalization.

The protected dense-reference loss of 4.63 points decomposed into **1.95 points [1.47, 2.44]** of redistribution within the original tokens and **2.68 [2.50, 2.87]** from added-key normalization. Flash's corresponding losses were **0.80 points [0.45, 1.17]** and **1.11 [1.03, 1.20]**. Both terms are larger for this protected model. This is an exact accounting decomposition of the recorded probability mixtures, before shortlist masking. [Conditional replay metrics](../../results/general_benchmarks_evidence_loss/compact-prefix-mass-summary.json) · [Lean algebra](SoftmaxStability.lean)
