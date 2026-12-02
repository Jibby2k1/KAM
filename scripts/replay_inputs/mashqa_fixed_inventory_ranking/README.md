# Fixed-inventory evidence retrieval on MASH-QA

The experiment keeps the original question and the complete ordered sentence list for each document. The primary role contains **411 components, 822 endpoints and 35,118 candidate occurrences**. The separate verification role contains **401 components and 802 endpoints**. The exact release names its files \`_test\` and \`_val\`, whose counts are reversed relative to the paper’s description. The reported roles follow the literal author archive names. [Independent components and frozen source](../mashqa_literal_role_source/README.md)

All selection uses original \`_train\` data disjoint by the source component graph. Fit sees 5,600 questions across 2,533 components, and tuning sees 1,000 across 383. The same frozen E5 vectors and complete sentence pools go to all comparators. The train-tuned hybrid uses 95% normalized cosine and 5% normalized BM25. Original and position-stratified permuted supervision share model size, initial values, exposures and candidate pools.

## Literal test results

| Scorer | Strict reversal | Complete@5 | Both complete@5 | Strict and both complete@5 | Macro AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 5.84% | 12.29% | 1.22% | 0.97% | 33.62% |
| Frozen cosine | 6.81% | 15.94% | 2.19% | 1.46% | 39.57% |
| Tuned hybrid | 7.06% | 15.82% | 1.95% | 1.70% | 39.92% |
| Permuted labels | 10.27% | 15.52% | 1.90% | 1.17% | 40.61% |
| Query-blind | 0.00% | 10.61% | 0.15% | 0.00% | 26.61% |
| Rank-16, original labels | 11.58% | 19.51% | 3.50% | 2.14% | 45.01% |

The strict twin requires both questions to put every question-specific support ahead of all supports exclusive to the other question. The registered strict effect against hybrid is **+4.53 [2.14, 7.01] percentage points**, with **5/5 favorable fits**. Ordinary complete@5 improves **+3.70 [1.90, 5.52] points** and joint@5 changes **+0.44 [−0.88, 1.80] points**. Both −3-point safeguards pass. The strict point estimate falls short of +5, so the compound primary criterion fails. The strict direction relative to permuted labels is **+1.31 [−1.17, 3.84]**. This leaves the extra contribution of correctly assigned labels uncertain for strict ranking.

In the 126 components whose support union fits in five, strict changes **+2.54 [−2.86, 8.10]** and ordinary completion **+8.81 [4.92, 12.86]** points. In the 285 higher-union components the respective effects are **+5.40 [3.02, 8.07]** and **+1.44 [−0.49, 3.30]** points. All components enter the primary analysis. Both endpoints individually fit in five slots in 285 components, a different set from the shared-union stratum. The primary intervals cross 20,000 paired source-component draws with paired seed draws.

## Separate literal validation role

Strict reversal is **12.77% vs. 7.23%** for the original supervision and hybrid, a gain of **+5.54 [2.74, 8.43] points**. Ordinary complete@5 is **17.68% vs. 13.97%** and jointly strict and complete@5 is **2.94% vs. 1.75%**. The literal validation role is a separate verification analysis. It provides no tuning or primary decision.

## Hardware and replay

All jobs used one HiPerGator RTX PRO 6000 from the Joel Harley allocation. Feature encoding jobs **53885794–53885797** completed in 25, 18, 18 and 18 seconds. Job **53885831** selected the fit in 21 scheduled seconds (15.081 seconds in the application). Job **53885832** ranked both sealed held roles in 8 scheduled seconds (0.345 seconds primary application, 0.385 seconds verification). The ranking application starts with cached embeddings and numerical lexical features. These clocks describe the experimental stages.

[Prospectively fixed gate](stage-v1/PROSPECTIVE_E451.md) · [Replay instructions](stage-v1/README.md) · [Frozen fit choices](receipts/selection.safe.json) · [Primary owner grade](receipts/grade-official-test.safe.json) · [Separate verification](receipts/grade-official-development.safe.json) · [Paired-score mechanism diagnostic](../mashqa_paired_midpoint/README.md)
