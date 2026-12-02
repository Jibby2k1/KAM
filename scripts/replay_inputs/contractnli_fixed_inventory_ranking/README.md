# Fixed-inventory ContractNLI evidence ranking

The publisher has 17 repeated hypotheses about contract clauses. This test uses original Entailment cases with author evidence and one full, unchanged candidate inventory for both selected hypotheses per contract. The held test comprises 64 disjoint contracts, 46 hypothesis pairings, 128 hypothesis endpoints and 11,030 candidate occurrences. Each assessed panel contains 16 distinct exact hypothesis templates. Fit and internal tuning contain all 3,530 original train Entailment rows split across document components and include all 17 templates. The measured transfer is to new contracts for known hypotheses. The evidence endpoints condition on annotated entailment and cover neither NLI classification nor novel query wording. [Source audit](../contractnli_fixed_inventory_scope/README.md) · [ContractNLI publisher paper](https://aclanthology.org/2021.findings-emnlp.164/)

| Held arm | Query macro AP | Complete@5 | Strict twin ranking | Strict and both complete@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 43.58% | 29.69% | 25.00% | 9.38% |
| Frozen cosine | 31.34% | 29.69% | 32.81% | 9.38% |
| Tuned cosine–lexical–type hybrid | 48.68% | 39.06% | 45.31% | 14.06% |
| Template position prior | 15.99% | 6.25% | 32.81% | 0.00% |
| Query-blind matched fit | 20.50% | 14.53% | 0.00% | 0.00% |
| Permuted labels matched fit | 32.85% | 31.09% | 47.50% | 12.81% |
| Rank 16 with original labels | 57.23% | 56.72% | 68.75% | 30.00% |

Against the tuned hybrid, the original-label head gains **23.44 [10.63, 36.56] points** in strict reversal, **17.66 [9.22, 26.25] points** in complete@5, and **15.94 [5.63, 26.56] points** in their twin conjunction. All five seeds favor the learned head for each endpoint. Model-side frozen score admission preceded owner grading. The registered strict gain and both one-sided −3 point safeguards pass. A crossed document-and-seed 95% sensitivity interval for strict improvement is **[9.38, 37.81]**. The query-blind control gives exactly the same candidate score bits to both hypotheses and zero strict twins. Mean AP is the mean across the selected hypothesis endpoints. [Held owner grade](receipts/owner-e430-test-grade.safe.json) · [Separate development grade](receipts/owner-e430-dev-grade.safe.json)

For frozen query embedding matrix Q the learned residual coefficient table is QUVᵀ. Every left-null relation of Q is inherited, and rank is bounded by both the factor width and rank of Q. With a supplied right inverse, an independent residual table of matching rank can be realized exactly. Width 16 on its own does not impose a smaller rank cap on a 16-row held-only table. The actual embedding rank is unmeasured here. A separate registered direct per-template model addresses whether cross-template sharing helps within this known catalog. [Checked template geometry](../retrieval_known_template_geometry_lean/README.md)

HiPerGator RTX jobs `53875341` and `53875343` encoded original train and held carriers in 26 and 22 seconds. Fit and selection job `53875799` completed in 24 seconds. Blind rank job `53876110` sealed both splits in 9 seconds. These are full job wall clocks on RTX PRO 6000. [Selection seal](receipts/rtx-selection.safe.json) · [Held rank seal](receipts/rtx-test-rank.safe.json) · [Matched ranker replay](ranker-v1/HANDOFF_E430.md) · [Owner grading replay](grader-v1/README.md)

## Stronger control on the same held contracts

The matched direct coefficient table reaches **76.88%** strict reversal, **62.97%** complete@5 and **39.06%** strict plus both complete@5. These are gains of **+8.13 [0.00, 16.77]**, **+6.25 [1.75, 11.00]**, and **+9.06 [1.82, 17.27]** points over the rank-16 score when crossing hypothesis-pair and seed resampling. The strict interval touches zero. All assessed queries are known exact templates. [Stronger comparator and matched study](../contractnli_direct_template_control/README.md)
