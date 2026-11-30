# Prune rarely used keys while retaining trained support weights

The matched support ablation found that learned key–value assignments and nonuniform read weights materially improve the fixed adapter. Native support counts suggest a concentrated bank, with effective counts of 12–23 from 256 slots, despite some rare selections in the final adapter layer. Test a smaller physical key and value bank while preserving native scoring and weighting on retained entries. [Measured weight and value interventions](FIXED_MEMORY_SUPPORT_ABLATION.md#matched-value-and-weight-interventions)

Take the 32 official PG-19 development books previously identified for support-temperature calibration. Hash-split them into 20 books to rank candidates by total native routed probability mass and 12 distinct books to select the size. Each corpus call still reads at most the native four supports. For each layer and seed, rank original addresses by probability mass, breaking ties by address. Compare compact banks of 32, 64 and 128 keys per layer, and one layerwise policy choosing the smallest cap from 16, 32, 64, 128 and 256 that retains at least 99.9% fitting mass. Score full-bank and all candidate schemes on the 12 books. Lock the smallest mean key count whose perplexity penalty is at most **0.10%** in all three seeds, with the full bank available as a fallback.

Use the selected scheme and the full bank on the two fixed 26-document 4K panels. Preserve initial checkpoints, weights, target labels and vocabulary scoring. Measure native-trajectory top-four containment and retained softmax mass independently of end-to-end scores. Use a physically sliced key and value table so the reduced routing dimension is exercised on the GPU. A practical win requires **at least 40% fewer scored keys**, a paired upper perplexity penalty at most **0.10%** in each domain, and **at least 3% lower paired median prefill time** with no p95 regression across both domains. Report measured timing and peak allocation separately from logical savings. The mathematical preservation condition assumes the original top set survives and ties are resolved consistently. [Selection and mass bounds](HardRead.lean)

## Held-out physical compaction

Disjoint PG-19 development selected **32 of 256 addresses per layer**, an **87.5%** reduction. The frozen test retained more than **99.3%** of native routing weight in the first three layers across both corpora and seeds. The last layer retained **93.3–97.3%**. Top-four identity was less stable than mass retention, with last-layer exact containment between **44.3% and 68.1%**.

| Corpus | Full PPL | Compact PPL | Paired relative change [95%] | Paired median 4K prefill saving |
|---|---:|---:|---:|---:|
| GovReport | 5.81710 | 5.81718 | +0.0015% [−0.0219%, +0.0253%] | 0.040% |
| WikiText | 6.85423 | 6.85547 | +0.0180% [−0.0076%, +0.0453%] | 0.070% |

Both upper loss bounds were below the **0.10%** fidelity margin. Incremental peak allocation was **466 MiB** in both variants, and prefill saved less than a tenth of a percent. The whole-model latency gate missed. On this backbone and load, reducing the scored bank alone did not move the end-to-end bottleneck. The experiment selects and removes rows from already fitted checkpoints. It leaves open the capacity needed earlier in training. [Decision and per-layer diagnostics](../../results/general_benchmarks_evidence_loss/fixed-support-pruning-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/fixed-support-pruning-scheduling.txt)
