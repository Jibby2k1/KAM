# How much more MuSiQue evidence could a head-level fallback expose?

A dense fallback that can mix full and sparse attention in four layers retained 78.71% of the dense mass on distant earlier evidence at the choice query, up from 75.43% for the existing whole-layer mask. The count of dense layer–query-head pairs is identical. This replays coverage on the original frozen Flash activations.

## Keep the development objective fixed

Use the original 48 development questions, 320 independent holdout questions and three Llama checkpoints. Average omitted mass on the earlier annotated passage outside block zero over the two query positions, both option orders and the three development checkpoints. As in the original selection, the result supplies a fixed mask for new prompts. The head-level variant can assign Flash to any complete group of four query heads sharing a key–value head. The number of dense layer–head pairs stays at 512 out of 1,024.

Use dynamic programming on those same development losses. Select the best whole-layer mask and verify it exactly reproduces the original sixteen-layer choices. Expand the admissible set to at most four, eight, sixteen, or thirty-two mixed layers. Calculate held-out coverage from the recorded Flash and protected attention mass for the heads chosen by each fixed mask. The saved tensors aggregate mass by query and head, so the result reports the three checkpoint effects without estimating question-level intervals. [Original per-layer and head audit](DISTANT_EVIDENCE_FALLBACK.md)

| Dense allocation | Actual mixed layers | Earlier evidence mass outside block zero at gold-passage end | Same mass at final choice |
| --- | ---: | ---: | ---: |
| All protected | 0 | 25.01% | 14.98% |
| Periodic whole-layer Flash | 0 | 59.67% | 57.49% |
| Development-selected whole layers | 0 | 83.77% | 75.43% |
| Complete head groups, up to four mixed layers | 4 | 86.06% | 78.71% |
| Complete head groups, up to eight mixed layers | 8 | 88.37% | 80.21% |
| Complete head groups, up to sixteen mixed layers | 16 | 90.91% | 84.43% |
| Complete head groups, unrestricted | 29 | 92.76% | 86.76% |

The four-layer mask improved final-choice coverage by 3.28 points, with gains of 3.44, 3.16 and 3.23 points on the three checkpoints. The extra groups cover more annotated keys on fixed states. A live mixed layer can change later states and introduces separate dispatch and head merging. The original whole-layer mask substantially improved attention coverage over periodic Flash at equal depth and showed no clear mirrored-retrieval improvement. Compare the new masks live before interpreting more coverage as higher accuracy. [Llama runtime and quality design](LLAMA_HEAD_FALLBACK_DESIGN.md)

[Frozen inputs and fixed masks](../../results/general_benchmarks_evidence_fallback/head-allocation.json) · [Replay script](../../scripts/analyze_kam_evidence_head_allocation.py)
