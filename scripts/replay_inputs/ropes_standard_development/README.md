# Official ROPES development exact match and word F1

All 1,688 author-labeled development questions receive the original background, situation and question, using a fixed short-answer instruction and the same Llama 3 chat template. The frozen KAM and dot adapters have equal parameter counts and matching training exposure in each of three seeds. They were selected before this benchmark. Untouched Llama 3 8B Instruct uses the same prompt and scorer. Greedy continuations have a fixed 64-token cap and the whole decoded answer goes to the author normalization and grading functions.

| Frozen reader | Original development EM | Original development word F1 | Exact-source-clean EM | Exact-source-clean word F1 |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 34.95% | 49.22% | 35.79% | 50.92% |
| KAM, three-seed mean | 54.78% | 66.45% | 74.12% | 79.84% |
| Dot, three-seed mean | 46.54% | 59.19% | 58.99% | 68.43% |

KAM minus dot is **+8.23 [0.44, 16.43] percentage points EM** and **+7.27 [0.30, 13.94] points word F1**. The paired 95% intervals resample complete source components and matched checkpoint seeds together for 8,192 draws. There are 51 components and three seed pairs. The per-seed differences are **+12.26, +12.20, +0.24** EM points and **+10.55, +10.69, +0.56** F1 points. With only three seed pairs, even unanimous seed directions give a two-sided exact sign-test p-value of 0.25 under the independent fair-sign null. The clean subset is descriptive. It retains 447 questions across seven components after exact exclusions against the available sources. Complete pretraining ancestry is unresolved. The official test stayed closed. The separate native evidence-swap audit did not admit a causal evaluation, so these are ordinary short-answer benchmark scores. [Paired-score figure and worked grading example](https://www.raulv.dev/KAM/evidence.html#ropes-paired-scores) · [Native source audit](../ropes_context_swap_source/README_E311.md) · [Author paper](https://aclanthology.org/D19-5808/)

## Execution and replay

Joel Harley RTX PRO 6000 jobs `53792878_0` through `53792878_6` completed in 88–136 seconds each. All seven passed the generated cache and batch parity checks before native inference. The 211 native batches each contain eight questions with prompt lengths 140–422. One of 11,816 model completions hits the cap, in dot seed 731201. None is blank under normalization. The measured native decode totals are 63.12–67.87 seconds for KAM, 71.83–85.22 for dot and 92.43 for untouched. Decode lengths can differ, and these clocks do not isolate an operator speedup.

UF DSI job `53795687` grades the seven sealed outputs. The author implementation and an independent implementation agree on every question and aggregate. The replay in job `53796380` reproduces the aggregate byte for byte. Both attest SHA-256 `7d3e93e97cf8335504314278759df5eb2a1a1a02c6ccfda51fceb026f6ac4cef`. An earlier grader launcher exited before scoring due to an extra argument. The repaired launcher uses the same seven sealed outputs, source and grader. [Complete numeric output](aggregate.json) · [Frozen protocol](PROSPECTIVE_E314.md) · [Exact author grader](https://github.com/allenai/contrast-sets/blob/e2b87316ba7b30093bc9ffbc340e6550cab79f67/ropes/evaluate_contrast_set.py)

Run `python3 -B verify_summary.py` in this directory to check the source-stage files, seven terminal and timing bindings, and the reported pooled and paired arithmetic from public aggregates. The source-stage archive includes the runner, independent grade code and generated fixture. Native predictions and gold are kept in the sealed scorer role, so public replay authenticates the published statistics and cannot regenerate the case-level bootstrap. [Runner handoff](HANDOFF_E314.md)
