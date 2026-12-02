# Exact rankings and cache reuse on HiPerGator

The experiment freezes numeric inputs and the selected rank-16 model for each original held workload. The stock pass runs the original batched residual and stable full score sort. The cached pass projects unique query and key vectors once, gathers factors on each batch, recomputes the original base dot and performs the same stable sort. Timed warm passes include index work, transfers and full stable ranking. They start with existing descriptors and embeddings, outside text encoding, corpus search and the language-model path. [Protocol and replay](stage-v1/README.md)

| HiPerGator device and case | Stock warm median | Cache warm median | Median paired speed ratio | All full ranks exact | Score bits changed | Cache bytes |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| CPU · 1,147 FinQA queries | 153.514 ms | 119.165 ms | 1.289× | Yes | 0 / 35,862 | 727,552 |
| CPU · 128 ContractNLI queries | 38.619 ms | 37.023 ms | 1.031× | Yes | 0 / 11,030 | 350,848 |
| RTX PRO 6000 · 1,147 FinQA queries | 9.243 ms | 7.772 ms | 1.189× | Yes | 7,846 / 35,862 | 727,552 |
| RTX PRO 6000 · 128 ContractNLI queries | 1.288 ms | 1.125 ms | 1.147× | Yes | 3,558 / 11,030 | 350,848 |

Across the fixed GPU workloads all ordered top-three lists and full rankings are unchanged. Maximum absolute logit difference is **3.81×10⁻⁶** on FinQA and **1.14×10⁻⁵** on ContractNLI. Allocated warmed peak rises from **65.32 to 78.22 MB** for FinQA and **55.71 to 67.80 MB** for ContractNLI. The rounded GPU logits are not byte-equivalent to stock. Each reported cold lane has one timed pass. Their largest one-time preload and build swings change direction across workloads. Treat the cold observations as individual commissioning runs. Warm ratios use 12 matched pairs per case. A subsequent exact-score variant needs to preserve original projection batch shapes and measure its own cold and warm cost.

HiPerGator CPU job `53877418` sealed both numeric workloads in 10 seconds. CPU job `53877789` completed the matched native and generated timing in 19 seconds. GPU job `53877790` completed the equivalent timing in 9 seconds. These are full Slurm wall clocks. [FinQA RTX run](receipts/results-rtx/finqa-test.safe.json) · [ContractNLI RTX run](receipts/results-rtx/contractnli-test.safe.json) · [FinQA CPU run](receipts/results-cpu/finqa-test.safe.json) · [ContractNLI CPU run](receipts/results-cpu/contractnli-test.safe.json)

## Exact-score follow-up

Preserving the original padded projection geometry restores score-bit equality on both RTX workloads while keeping warmed gains of 1.291× and 1.231× for the complete score-and-sort operation. The larger cache raises peak allocation. [Exact projection and matched cold measurement](../retrieval_occurrence_projection_cache/README.md)
