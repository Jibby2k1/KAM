# Matched adapters on the complete Adversarial NLI test rounds

SciFact gave the residual KAM and dot adapters similar claim-verification accuracy under matched abstracts. Compare the same three-seed adapters and untouched Llama-3 8B Instruct on adversarial natural-language inference. Use the author's ANLI v1.0 archive, all **1,000** R1, **1,000** R2 and **1,200** R3 test examples, with public label and verifier-vote digests pinned. The R3 panel includes six genres with 200 cases each. Keep all source examples, including choices whose verifier votes split 2–1. The test set identifies transfer for these checkpoints, with base-model training overlap unknown. [Dataset and archive](https://github.com/facebookresearch/anli/) · [Original paper](https://aclanthology.org/2020.acl-main.441/) · [Verifier votes](https://github.com/facebookresearch/anli/blob/main/mds/verifier_labels.md)

Use the original premise and hypothesis and no demonstrations. Offer entailment, contradiction and neutral as three defined labels. Keep explanation and verifier metadata outside the prompt. Rotate the labels over A, B and C and average the aligned logits before prediction. Record first-order and all-orders-strict accuracy separately. Report multiclass accuracy, macro F1, per-label F1 and three-choice log loss, including the R3 agreement and genre strata. Count exact ties as misses for accuracy. On R3 also evaluate the unchanged hypothesis with its premise withheld, then measure the change in probability of the publisher’s original gold label. The control estimates use of the premise and carries no new gold label. [Balanced choice identity](ChoiceRotation.lean) · [Preparation and paired analysis](../../scripts/eval_kam_anli.py)

The primary comparison is **R3 pooled KAM minus dot accuracy**. Require at least two points of improvement, positive lower 95% bound in a paired source-premise bootstrap, and a favorable effect in at least two seeds. Secondary rounds and strata remain descriptive. Fit nothing to ANLI. Use the fixed development-selected KL 0.5 adapters and no label calibration. Identical test materials produce 13,200 presentations per checkpoint with all prompts at or below 278 tokens. Run all matched readers on HPG L4s. Record length-bucketed throughput with a fixed padded token budget. The throughput excludes tokenization and model loading. [Matched checkpoint selection](MATH_KL_TRANSFER.md) · [Slurm runner](../../slurm/kam_anli.sbatch)

## Complete matched test results

| Test round | Metric | Untouched Llama | KAM | Dot |
|---|---|---:|---:|---:|
| R1 | Pooled accuracy | 50.70% | 50.87% | 49.90% |
| R2 | Pooled accuracy | 48.10% | 48.53% | 48.10% |
| R3 | Pooled accuracy | 46.67% | 46.81% | 46.53% |
| R3 | Macro F1 | 44.31 | 44.29 | 43.96 |
| R3 | Contradiction F1 | 39.27 | 38.16 | 39.25 |
| R3 | Three-choice NLL | 1.994 | 1.822 | 1.531 |

The primary KAM gain was **0.28 [−0.65, 1.22] points**, with seed effects **0.00, −0.17 and +1.00**. It missed the two-point threshold. The R1 effect was **+0.97 [0.13, 1.81]** as a secondary comparison. On R3 the primary ordering was similar between the 820 unanimous and 380 nonunanimous verifier cases, with the latter group harder for all models. [Full results, strata, and throughput](../../results/general_benchmarks_evidence_loss/anli-test-summary.json) · [Original numeric receipts](../../results/general_benchmarks_evidence_loss/anli-test-outcomes.json.gz) · [Completed L4 jobs](../../results/general_benchmarks_evidence_loss/anli-test-scheduling.txt)

Providing the premise raised pooled R3 accuracy from **38.28% to 46.81%** for KAM and **37.92% to 46.53%** for dot. At the same time, gold log loss increased by **0.376** and **0.244** nats, respectively. Gold log loss mixes the ordering and confidence of the predicted probabilities. Use separate development premises for a temperature calibration before attributing the loss changes to miscalibration. The R3 hypothesis-only control retains the original gold label for measurement.

At inverse temperature \(t\), the negative log probability of a fixed gold label is \(\log\sum_j e^{t s_j}-t s_\text{gold}\). Its first derivative is the softmax average score minus the gold score. Its second derivative is the softmax variance of the scores. Averaging these convex losses preserves convexity, and any positive scale preserves all label orderings and exact ties. This motivates a single-scalar calibration on held-out premises. [Derivative, variance, and convexity in Lean](TemperatureCalibration.lean)

## Calibration on disjoint development premises

Keep the original R3 test logits, checkpoints and label order fixed. Rescore the publisher's R1 and R3 development splits after excluding rows whose normalized premise matches any R3 test premise exactly. This removes 309 R1 and 149 R3 development rows and retains **691 R1** and **1,051 R3** examples. Fit a separate positive inverse temperature per checkpoint and prompt condition by minimizing three-class NLL. Use R3 development for both full and hypothesis-only scoring and R1 development as a cross-round check on full scoring. The fit uses no test labels. The premise audit checks exact normalized matches. It leaves paraphrase overlap and pretrained exposure unknown. [Calibration code and lock checks](../../scripts/calibrate_kam_anli_probabilities.py)

| R3 full premise | Accuracy | NLL raw → calibrated | Brier raw → calibrated | ECE raw → calibrated | R1-fit NLL |
|---|---:|---:|---:|---:|---:|
| Untouched Llama | 46.67% | 1.994 → 1.030 | 0.837 → 0.619 | 35.95% → 1.92% | 1.034 |
| KAM | 46.81% | 1.822 → 1.031 | 0.819 → 0.620 | 33.73% → 2.84% | 1.035 |
| Dot | 46.53% | 1.531 → 1.034 | 0.775 → 0.621 | 29.65% → 3.97% | 1.036 |

Positive rescaling preserved the predictions for every test presentation. ECE uses ten equal-width bins and is descriptive. With each prompt condition calibrated separately, the NLL difference for supplying the premise changes from **+0.376 to −0.052** for KAM, **+0.244 to −0.049** for dot and **+0.448 to −0.051** for untouched Llama. The calibrated paired 95% intervals are **[−0.070, −0.034]**, **[−0.068, −0.031]** and **[−0.070, −0.032]** over the **1,128** unique R3 premises. All three checkpoints benefit from premise information after this calibration. The remaining label accuracy gap against the controls is small. [Calibration summary and paired intervals](../../results/general_benchmarks_evidence_loss/anli-calibration-summary.json) · [Original development logits and fit lock](../../results/general_benchmarks_evidence_loss/anli-calibration-outcomes.json.gz) · [HPG L4 scheduler receipts](../../results/general_benchmarks_evidence_loss/anli-calibration-scheduling.txt)

A separate development-locked contrast used premise-withheld logits to test a removable ranking bias. Changes in accuracy were below 0.20 points and uncertain for both fitted arms, and unit subtraction worsened NLL. [Contrast results](ANLI_CONTEXT_CONTRAST.md#frozen-r3-contrast-results)
