# Local representation capacity and shared directional learning on MASH-QA

Every scorer uses the same frozen 384-dimensional E5 features. The ordinary full residual learns mean-positive list likelihood. The directional residual learns the signed exclusive comparisons between two independently scored queries. The swapped control reverses those same signs. All three start from the same zero residual, use the exact same 235 training pairs and ridge 0.10, and pass independent FP64 objective gap checks before scoring. The original 50 tuning pairs are diagnostic only. No seed retuning or pair labels enter the 1,544 one-query scored rows. All 772 previously reserved publisher-training components are retained.

| Frozen assessment | Exact paired direction | Raw strict reversal | Endpoint complete@5 | Strict and both complete@5 |
| --- | ---: | ---: | ---: | ---: |
| Zero residual | 51.68% | 4.92% | 16.19% | 1.30% |
| Full ordinary likelihood | 52.20% | 6.74% | 15.41% | 1.42% |
| Full directional loss | 52.33% | 5.05% | 16.39% | 1.42% |
| Full swapped directional labels | 51.81% | 4.40% | 15.61% | 1.42% |
| Directional residual truncated to rank 16 | 52.33% | 4.79% | 16.45% | 1.42% |

The full directional model beats ordinary by one pair, **+0.13 [−1.04, +1.30] percentage points**, and beats swapped by four pairs, **+0.52 [−1.04, +2.07]**. Both registered +5-point gates miss. The directional check combines both scores after single-query inference. The positive direction rate and raw strict success remain separate outcomes.

Three exact or independently checked diagnoses distinguish capacity from learning.

- **Local capacity.** A proposed separating key direction was checked exactly on the stored dyadic key vectors for every one of the 772 pairs. All 368 directional failures have a local rank-one witness if each pair may choose its own fitted residual. This leaves the existence of one common residual across the whole assessment to a separate test.
- **Objective rank capacity.** The full directional iterate has objective **0.560929** with independent gradient gap bound **0.00000712**. The checked finite-precision spectral lower bound for any rank-16 residual is **0.565171**, at least **0.004242** higher, above the registered 0.002 materiality floor. The observed rank-16 truncation has objective 0.565245. The full and truncated scorers each get **404** directions right, with one gain and one loss at rank 16. The spectral bound concerns the regularized training objective.
- **Observed span.** The 235 training query differences have numerical rank 235 across the three fixed singular cutoffs, inside a 384-dimensional query space. An exact null component is invisible to the directional data terms. An independent numerical projection estimates how the resulting train-equivalent perturbations can change held signs under a Frobenius budget. Ridge chooses a minimum-norm extension under the checked assumptions. [Fixed-width null construction](../retrieval_train_null_rank_lean/README.md) · [Exact ridge and constrained bound](../retrieval_directional_ridge_certificate_lean/README.md)

HiPerGator CPU job **53900122** completed the fit, fixed tuning diagnostic and blinded rank. Earlier job **53899275** stopped during dependency import and opened no model or assessment inputs. The retry supplied the pinned thread-control library and used identical scientific source. The owner then verified the numeric inputs and joined the original source labels locally. The capsules contain source and aggregate receipts. [Proof of the original training roles](receipts/proof.safe.json) · [Fit and width certificate](receipts/fit.safe.json) · [Blind ranking](receipts/rank.safe.json) · [Paired results](receipts/grade.safe.json) · [Exact truncation transitions](receipts/rank16-transitions.safe.json)
