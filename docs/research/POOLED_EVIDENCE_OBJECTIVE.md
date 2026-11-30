# Train on the score used to select the evidence

The deployed mirrored rule compares the average of two gold-relative margins, one for each answer order. Training usually averages two independent logistic losses. These objectives differ even when the average margin is fixed. Let the signed margins be $m_1,m_2$ and $g=(m_1+m_2)/2$. Then

$$
(1+e^{-m_1})(1+e^{-m_2})-(1+e^{-g})^2
  = (e^{-m_1/2}-e^{-m_2/2})^2.
$$

So the independent loss bounds the pooled loss and also penalizes disagreement between the margins. The pooled loss is invariant under equal and opposite slot shifts. This fact holds for fixed scores. It leaves the consequences of shared adapter parameters, regularization, data, and optimization to the experiment. [Lean proof of identity and loss ordering](EvidenceLoss.lean) · [Measured answer-order effects](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#what-changes-when-the-margins-are-combined-first)

## Matched continuation

Start from each of the same three frozen top-four-linear checkpoints. For each seed, train two protected-attention continuations. Use the same 128 PG-19 windows and 128 HotpotQA evidence pairs, the same saved Flash teacher and KL weight, and the same adapter, learning-rate schedule, and supervised weight. Run both evidence presentations in one batch for both arms. Compute per-view logistic loss in one arm and logistic loss of the signed mean in the second. The likelihood and KL steps, backward exposure, precision, and batch shapes otherwise match. Keep the earlier separately computed evidence run as historical context. The new per-view arm is the matched comparison.

Pilot both objectives for three steps using the first seed. Require the same parent, teacher, and exposure hashes, finite positive gradient norms, different trained parameters, and less than 80 GiB allocated for each pilot. Freeze the final step and use no dataset to tune weights or thresholds. Score the unchanged 4K and 8K PG-19, HotpotQA, and MuSiQue test panels with both protected and full Flash inference. Also score the held-out 2Wiki transfer with protected inference at both lengths. The older reports audit exclusion of the training questions and passage identities. [Matched source study](EVIDENCE_LOSS.md) · [2Wiki holdout audit](EVIDENCE_LOSS_TWOWIKI_TRANSFER.md)

The primary outcome is mirrored endpoint recovery at 8K on the 256-question HotpotQA holdout under protected inference. Require **at least +5 points**, a paired family-bootstrap lower bound above zero, and positive effects in at least two seeds. Guard against a relative PG-19 perplexity increase above **1%** and a mirrored 2Wiki decline above **2 points** at 8K on the point estimates. Report effect intervals, linked and unlinked strata, both separate A/B decisions, midpoint and slot-score distributions, training throughput, and peak allocated memory. Compare at fixed exposure. This is a diagnostic on established held-out panels. A positive result advances to a new native panel before a general claim. [Runner](../../scripts/kam_pooled_evidence_objective.py)


## Matched training and held-out retrieval

Six checkpoints completed the same 128 steps. Each seed's two arms matched initial, teacher and exposure hashes before training. Peak allocation was **47.46 GiB** in every run, with throughput **7,486–7,568 input tokens per second** across all jobs. The final artifact hashes differ for the two objectives. [Training and scoring receipts](../../results/general_benchmarks_evidence_loss/pooled-objective-outcomes.json.gz) · [Scheduler record](../../results/general_benchmarks_evidence_loss/pooled-objective-scheduling.txt)

| Frozen 8K panel | Inference | Separate loss | Pooled loss | Paired change and 95% interval |
|---|---|---:|---:|---:|
| Fresh HotpotQA, 256 | Protected | 68.23% | 71.22% | +2.99 [−0.26, 6.12] pp |
| Fresh HotpotQA, 256 | Flash | 76.56% | 80.34% | +3.78 [1.17, 6.38] pp |
| Existing HotpotQA, 128 | Protected | 77.08% | 78.13% | +1.04 [−3.39, 5.47] pp |
| MuSiQue, 128 | Protected | 53.65% | 54.17% | +0.52 [−4.50, 5.73] pp |
| 2Wiki, 128 | Protected | 52.60% | 54.43% | +1.82 [−3.39, 7.29] pp |

The protected primary gate missed. The matched per-seed changes were **−0.39, −1.56, and +10.94 points**. The linked protected stratum gained **6.51 [2.34, 10.68]** points, and the unlinked stratum changed **−0.52 [−5.21, 4.17]** points. Both are descriptive subgroups of the failed primary test. The 8K protected PG-19 perplexity guard passed at **11.9170 → 11.9102**, and the 2Wiki point estimate passed its quality guard. [Per-seed results, strata and all length cells](../../results/general_benchmarks_evidence_loss/pooled-objective-summary.json)

On the fresh protected panel, the pooled objective increased the mean signed mirrored margin from **0.62 to 1.08** while raising median absolute slot preference from **0.56 to 5.75** logits. Accuracy when both presentations had to work individually fell from **37.11% to 8.72%**. Pooling leaves the slot center unconstrained. This result ties the change in training objective to an observed shift that matters for any single-presentation reader.
