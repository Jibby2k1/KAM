# FinQA official-test sensitivity

The original E424 and E428 checkpoints and their already selected comparators score all 1,147 questions and 35,862 original candidates in the publisher test file. The 167 native question twins come from 136 conservative report components. This is an official-split descriptive replay. There are 1,038 questions in report components exposed during earlier fit, tuning or assessment. The separately locked report-separated panel has 109 questions in 36 components and 19 twins in 16 components, below the prospective floors. None of these outcomes estimates answer correctness. [Prior source audit](../finqa_held_source/README.md) · [FinQA publisher paper](https://aclanthology.org/2021.emnlp-main.300/)

| Arm | Complete@3 | Complete@5 | Recall@3 | Recall@5 | Strict twin ranking | Strict and both complete@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 57.28% | 71.05% | 71.12% | 81.68% | 78.44% | 52.10% |
| Frozen cosine | 58.94% | 69.31% | 72.29% | 81.02% | 78.44% | 54.49% |
| Tuned hybrid | 64.52% | 77.24% | 78.65% | 87.46% | 82.04% | 60.48% |
| Rank 16, original | 70.60% | 80.59% | 82.40% | 89.68% | 71.62% | 61.08% |
| Rank 16, genuine rival auxiliary | 70.43% | 80.52% | 82.23% | 89.56% | 72.10% | 61.20% |
| Rank 16, matched background auxiliary | 70.41% | 80.59% | 82.25% | 89.54% | 71.86% | 60.48% |

Against the tuned hybrid the original ranker gains **6.09 [2.95, 9.30] points** complete@3, and its strict ranking drops **10.42 [5.19, 15.65] points**. The joint change is **+0.60 [−5.80, 7.23] points**. The genuine auxiliary compared with matched background changes strict ranking by **+0.24 [−1.92, 2.56] points** and complete@3 by **+0.02 [−0.54, 0.58] points**. All intervals cross conservative report-component and seed resampling. On the locked small disjoint panel, the original ranker versus hybrid is **+0.92 [−6.38, 7.82]** complete@3 and **−10.53 [−24.71, 2.73]** strict. Interpret these as exploratory estimates after the failed panel capacity check. [Owner aggregate and all arms](receipts/owner-grade.safe.json)

The registered same-runtime NLL baseline and original head rank bits match. This comparison retains the full original pool, including 41 questions with more than three required rows. E5 encoding ran on HiPerGator RTX PRO 6000 job `53875250` in 19 seconds. Blind scoring ran on the same hardware class in job `53875883` in 6 seconds. These are Slurm wall clocks for whole registered jobs. The owner grade authenticated the blind receipt before reading evidence positions. [Encoding](receipts/rtx-encoding.safe.json) · [Blind score seal](receipts/rtx-rank.safe.json) · [Generated GPU fixture](receipts/rtx-generated.safe.json) · [Replay commands](stage-v1/HANDOFF_E431.md)
