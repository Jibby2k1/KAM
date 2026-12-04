# Trained covariance factors improve early sample efficiency

All three learners can express the same effective matrix on this generated task, and every frozen random dictionary has full row rank. Across 12 fresh paired fits and unseen lengths of 8, 12 and 16 clauses, the trained-factor model leads across the first three label budgets by **10.32 [10.08, 10.56] percentage points** over frozen factors and **4.89 [4.65, 5.13]** over the direct matrix. Every paired fit has both early effects in the same direction. The four held intervals are jointly calibrated over whole families within fixed fit, length and oracle-gap strata. [Registered protocol](PROTOCOL.md) · [All matched held counts](parameterization.safe.json.gz)

| Distinct labels | Fully trained | Frozen factors | Direct matrix |
| ---: | ---: | ---: | ---: |
| 128 | 75.05% | 68.39% | 69.48% |
| 512 | 97.42% | 79.14% | 88.35% |
| 2,048 | 98.86% | 92.84% | 98.84% |
| 8,192 | 99.54% | 98.77% | 99.93% |

At the last budget, the frozen alternative is **−0.77 [−1.01, −0.53] points** relative to the trained model, and the direct matrix is **+0.40 [+0.16, +0.64] points**. Both pass the −2-point terminal bound. Both miss the prespecified requirement to pass at the early and terminal budgets. These endpoints establish behavior at the measured exposures. They leave long-run convergence and real-document transfer open.

Four disjoint development fits independently choose **0.045** for all three arms from 0.005, 0.015 and 0.045 using mean early unseen accuracy. Under the original common rate **0.015**, the full model still leads by **9.37** and **5.60** points early. The terminal direct–full difference changes direction to **−0.38 points**, while the frozen difference is **−4.70 points**. That common-rate comparison was descriptive. The matched stocks, ordered labels and number of updates are exactly shared across arms. Their trainable parameter counts and effective AdamW geometry differ. This result identifies an early learning benefit for trainable factorization within this task and tested optimization. [Independent development selection](selected-rates.safe.json) · [Prespecified checkpoint gain analysis](GAIN_DIRECTION_PROTOCOL.md)

Both complete independent replays match byte for byte. Development fit lock `6e0c9ddeac9a5bbc9ca11c1b8c05928c8388db4375e1296f3cf39c9b56984a64` seals 144 weights. The rate selection SHA-256 is `165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3`. The main fit lock `517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde` seals all 288 weights before generating seen or unseen panels. The uncompressed held aggregate SHA-256 is `7295fb3e5fc826b9a5d59fe42428e4fe0e354e2210506e1138f646c42c2d341b`. [Runner](run_parameterization.py) · [Fixtures](fixture_parameterization.py)
