# Live top-four versus soft token attention on LAMBADA

The six matched adapters finish at similar LAMBADA final-word accuracy. Top-four scores **71.95%** with full context and soft attention scores **71.83%**. The paired difference is **+0.12 [−0.17, +0.39]** percentage points. The practical threshold was two points. Full token perplexity changes by **+0.068% [−0.238%, +0.521%]**, missing the one-percent secondary gate in either direction. [Aggregate](receipts/aggregate.json) · [Frozen protocol](source/PROTOCOL.md)

| Reader | Full greedy word accuracy | Full word PPL | Full token PPL | Last-32 word accuracy |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama, descriptive reference | 71.86% | 3.105 | 2.457 | 31.36% |
| Soft linear, matched | 71.83% | 3.379 | 2.628 | 30.56% |
| Top-four linear, matched | 71.95% | 3.382 | 2.630 | 30.73% |

All six actual checkpoints pass the optional earlier-key masking gate. The hard-minus-soft difference in the full-versus-local word accuracy change is **−0.05 [−0.39, +0.28]** points. Conditions use all **5,153** E164 test rows with **6,494** target tokens and preserve absolute token positions and full physical tensors. All in-run scoring uses explicit eager live attention and identical full Llama. Timing is workload bookkeeping for the tested operators. Sparse deployment has separate implementation and memory behavior. [Earlier-context fixture](receipts/timing-admission.json) · [Untouched reference and source fidelity](../lambada_context/README.md)

The selected soft-linear and top-four-linear checkpoints share the same frozen Llama, architecture dimensions, three paired seeds and registered PG-19 adaptation schedule. Both use the original jointly selected continuation step 1,024. The experiment estimates performance on these LAMBADA rows. Full PG-19 and Llama pretraining overlap remains unknown. [Original fit and validation](../../../docs/research/LIVE_SELECTOR_TRAINING_SCALE.md) · [Original checkpoint commitments](source/selector-pins.json)

HPG job **53734821** completed in **6 min 43 s** on one Joel RTX PRO 6000. All six output files were sealed before grouped grading. Only aggregate scores, source code and identity commitments are included. Run `python3 -B verify_public.py` to check the frozen denominators, identities and result. [GPU accounting](receipts/slurm-accounting.txt) · [Output seal](receipts/score-seal.json)
