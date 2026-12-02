# Bit-exact padded projection cache on HiPerGator

The stock rank-16 scorer applies query and key projections to the original B32 batch tensors. The alternative computes those exact projections at cache build with the same batch shapes, operands and operations. Each timed reuse still computes the original base dot, residual reduction, transfers and stable full ranking. The cache stores projections and no scores or ranks. This preserves the numeric shape that the earlier uniqueness-based CUDA experiment changed. [Exact source and fixture](stage-v1/README_E439.md) · [Earlier deduplication comparison](../retrieval_cached_factors/README.md)

| Device and locked scope | Stock warmed median | Cached warmed median | Median paired speed ratio | Full score bits and ranks |
| --- | ---: | ---: | ---: | --- |
| CPU · FinQA | 147.720 ms | 106.118 ms | 1.395× | Exact |
| CPU · ContractNLI | 36.816 ms | 25.290 ms | 1.459× | Exact |
| RTX PRO 6000 · FinQA | 9.374 ms | 7.226 ms | 1.291× | Exact |
| RTX PRO 6000 · ContractNLI | 1.319 ms | 1.073 ms | 1.231× | Exact |

All 35,862 FinQA and 11,030 ContractNLI candidate score bits and full stable ranks match stock across all registered warmed, cold and untimed checks. Each warm study has 12 matched pairs and each cold study 8. Logical cache storage is 7.162 MB FinQA and 1.751 MB ContractNLI. Warmed-scope peak GPU allocated memory goes from **65.32 to 84.65 MB** and from **55.71 to 69.20 MB** respectively. The median paired cold overhead is **3.023 ms** and **0.654 ms**. Under the measured warm savings the estimated recovery takes **two** or **three** future passes after the first cold pass. These are fixed-workload estimates including the full score-and-rank operation, outside feature encoding or upstream corpus search.

HPG CPU job `53883096` completed in 34 seconds and RTX `53883099` in 13 seconds, including fixtures and both native cases. [RTX FinQA](receipts/cuda-v1/finqa-test.safe.json) · [RTX ContractNLI](receipts/cuda-v1/contractnli-test.safe.json) · [CPU FinQA](receipts/cpu-v1/finqa-test.safe.json) · [CPU ContractNLI](receipts/cpu-v1/contractnli-test.safe.json)