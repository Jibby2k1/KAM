# A separate evidence-sufficiency score for QASPER

The 32-query Flash window improved open-answer F1 over protected routing but rejected fewer genuinely unanswerable questions. The first-token margin had a sharp finite-panel trade-off. This experiment tests a new score from the same frozen reader state and measures whether it reacts to a controlled change in the evidence. [Prior cutoff bound](QASPER_ABSTENTION_FRONTIER.md) · [Source benchmark](https://aclanthology.org/2021.naacl-main.365/)

## Paper separation and evidence pairs

| Split | Native unanswerable | Supported with a paired edit | Other supported | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 6 | 62 | 28 | 96 |
| Calibration | 8 | 16 | 32 | 56 |
| Test | 16 | 44 | 52 | 112 |

Exclude the actual papers enrolled in earlier QASPER evidence, binary, open-answer, and abstention fixtures and exclude the frozen reader's known adaptation titles and questions. Require distinct paper IDs, normalized titles and questions, question IDs, and intact input digests across all three splits. The unused publisher development and training sets have almost no native unanswerable full articles left at 8K. For overlong articles, use the same first-complete-paragraph-prefix rule for all cohorts, preserving the question, instructions, and decode budget. A supported question must retain at least one complete mapped annotation. Report native and supported metrics separately for full and cropped articles. Unused publisher test papers may enter any split after checking earlier fixture IDs. The phase in this experiment is committed per paper before extracting hidden states. [Frozen manifest and input commitments](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-manifest.json) · [Builder](../../scripts/prepare_kam_qasper_sufficiency.py)

In the paired cohort, all annotations must have uniquely mapped text support, and every extractive alias must contain at least two normalized tokens. Remove the union of annotated evidence. Each edited span is replaced with the same count of tokens from a non-support paragraph in the same paper. The sham puts the identical replacement into a nearby eligible non-support slot and preserves the annotated witness. Input length, question, positions outside the altered spans, and number of edited tokens are held fixed. Reject cases with a surviving literal answer alias after evidence removal or an absent alias under sham. This is a mechanically checked intervention on annotated and literal support. Remaining alternative semantic evidence can still affect the score. Compare removed, sham, and intact as separate paired conditions. Sham locations and exact replacement ranges are in the manifest.

## Score, fit, and cutoff

Use the last prompt position of the existing 32-query Llama reader. Apply a fixed 32-dimensional Rademacher projection and fit one shared affine score with all three frozen checkpoints. An increasing score indicates insufficiency. Balance the native/supported logistic term by class and average it equally with a paired logistic term penalizing a low removed-minus-sham score. Standardize coordinates on train with a 0.1 scale floor. Use an L2 ridge coefficient of 0.1 including the intercept, then fold the coordinate transform into the exported float32 weights and bias. The matched comparator uses the original first-token abstention margin.

Use only intact calibration cases to choose the score cutoff. Maximize recovered native abstentions with at most one point of mean supported F1 loss and at most two points in any checkpoint, including the policy with no override. Apply the same bounds to the common and checkpoint-specific margin controls. The checkpoint-specific comparator searches the product of all admissible per-seed thresholds. Test GPU jobs require the committed fit and cutoff receipt with correct manifest and runtime hashes. Test tokens and outputs remain outside the staging directory before that lock.

At inference, the score reuses the first forward pass. The override emits the canonical abstention and ends that sequence before greedy decoding. The runner checks that outputs for non-overridden examples match ordinary 32-query decoding. HPG comparisons use identical BF16 RTX PRO 6000 batches of four, matched token buckets and checkpoint weights, a 24-token decode cap, and rotating execution order. Report batch p50/p95 time to first decision and complete generation, and paired batch latency change. Margin control quality is replayed from fixed outcomes.

## Decisions

- Evidence sensitivity requires removed scores above sham on at least 60% of paired seed-paper outcomes, counting ties as one half, and a paired 95% paper-bootstrap lower bound above 50%. Report removed-minus-intact, sham-minus-intact, and the first-token margin on the same pairs.
- Native recovery requires at least five percentage points over ordinary 32-query Flash, a paired lower bound above zero, and a positive effect in at least two of three seeds. Supported F1 noninferiority requires a paired 95% lower bound no lower than −2 points.
- Report decisions separately. The native panel has 16 independent papers, and intervals resample papers jointly across the three checkpoints conditional on these checkpoints. Include protected and full Flash as matched reference readers. [GPU runner](../../scripts/eval_kam_qasper_sufficiency.py) · [Fit and paired analysis](../../scripts/fit_kam_qasper_sufficiency.py)

## Mathematical checks

The paired feature vector is $(x_{\mathrm{removed}}-x_{\mathrm{sham}},0)$. A common feature shift and the intercept cancel exactly. In the fitted objective, each signed feature $v_i$ contributes $a_i\ell(\theta^\top v_i)$ for $a_i\ge0$ and $\ell(z)=\log(1+e^{-z})$. Its slope is increasing. For displacement $u=a-b$, every logistic term in $\langle \nabla L(a)-\nabla L(b),u\rangle$ is nonnegative. The ridge term contributes $\lambda\|u\|^2$. Lean verifies that the real-valued ridge-logistic gradient is strongly monotone. It follows by Cauchy–Schwarz that a candidate with gradient residual $r$ lies within $\|r\|/\lambda$ of the stationary point. The associated score error is bounded by this radius times the feature norm. The numerical optimizer logs the gradient residual before float32 export.

Lean also checks $(hP)w+b=h(Pw)+b$. Folding the fitted projection and weights into one vector would remove a matrix multiply stage. Equivalence in finite precision requires a separate rounding and threshold-distance check.

For an add-only action on $n$ native papers, let $m$ be the number with any recovered seed outcome. The probability of zero recovery in an exact paper bootstrap is $((n-m)/n)^n$. On the sixteen-paper test, three improved papers leave 3.61% of resamples at zero while four leave 1.00%. This explains why a nominal five-point gain concentrated on a few papers can miss the lower-bound criterion. [Lean source](SufficiencyProbe.lean) · [Compiler and axiom audit](../../results/general_benchmarks_evidence_loss/all-lean-verification.txt)

As a fixed diagnostic, report native-versus-supported score AUC for the probe, the first-token margin, the clipping indicator, and prompt length. Also report AUC within the clipped and full cohorts. Paired interventions hold prompt length fixed. The diagnostic adds an exact discrete native paper-bootstrap interval. A retrospective exact shared-cutoff sweep compares the attainable rankings under zero-, one-, and two-point F1 budgets and checks the minimum at the five-point target. These analyses leave the selected cutoffs and prespecified decisions unchanged. [Nuisance and bootstrap analysis](../../scripts/analyze_kam_qasper_sufficiency_controls.py)

## Secondary margin-plus-evidence replay

The independent probe and the original marker may carry different signals. Freeze one diagnostic blend using the original margin plus the probe score scaled so that the median absolute probe contribution on training edit pairs is half the median absolute margin change. The scaling uses the train pairs only. Use the same calibration risk limits and shared cutoff search as the primary experiment. On untouched test outcomes, replay the blend and report paired evidence direction, native abstention, and supported F1. The blend is a quality replay from recorded scores with no additional latency claim. [Locked blend](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-blend-choice.json) · [Replay code](../../scripts/analyze_kam_qasper_sufficiency_blend.py)

## Locked calibration result

The fitting run used 186 matched training edit pairs across the three checkpoints. The reported gradient norm was $7.69\times10^{-9}$, which gives an estimated distance bound of $7.69\times10^{-8}$ in the standardized parameter coordinates for the real-valued problem. The calibration papers gave the probe no recoveries within the prespecified loss budget, so its selected policy is no override. The shared original margin recovered one of 24 native seed-paper outcomes at a 1.00-point supported F1 cost. Separate per-checkpoint margin cutoffs recovered three at a 0.16-point cost. The secondary blend recovered two at a 0.78-point cost. These are development results. [Training fit](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-probe-fit.json) · [Cutoff lock](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-choice.json)

The HPG lock completed at 8:45:48 PM Eastern, with the test input still separate. The exported weights and cutoff choices matched an independent workstation fit exactly. The controller checked the HPG receipt hash and then staged the test input. [Signed release receipt](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-release.json) · [Training and calibration receipts](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-dev-outcomes.json.gz)

## Secondary objective ablation

On the projected training states, compare native-only supervision, an equal mixture, and pair-only supervision with the same ridge and matched paper splits. The pair-only arm uses no native labels to fit the score. Fit these variants on train and choose cutoffs on the same calibration budget. The development AUC identified pair-only as the stronger candidate, so freeze that arm alone for a secondary readout on the test states before inspecting test outcomes. Its quality is replayed against matched 32-query outputs. This ablation does not change the primary decisions. [Development scores and locked weights](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-objective-choice.json)

The native-only, joint, and pair-only heads achieved calibration native AUC of 0.369, 0.549, and 0.736. The original first-token margin reached 0.774 on those eight native papers. Every standalone head selected no override under the joint mean and per-checkpoint F1 constraints. These calibration figures describe a small development cohort.

## Projection folding microbenchmark

With the locked joint weights and synthetic BF16 hidden states, the folded FP32 CPU readout took 3.06 µs per batch of four versus 39.11 µs for the two multiplies. It reduced readout weight storage from 524,416 to 16,384 bytes and the largest score difference across 4,096 states was 9.5e-07. This microbenchmark measures readout arithmetic. Full-reader timings are collected separately on HPG. [CPU timing receipt](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-fold-cpu.json) · [Reproduction code](../../scripts/benchmark_kam_qasper_probe_folding.py)

On the RTX PRO 6000, the same fold reduced B4 scoring from **38.83 to 8.56 µs** on 72 calibration states across the three checkpoints. The largest FP32 score difference was **$7.15\times10^{-7}$**. These are synchronized readout measurements. [GPU timing receipt](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-fold-gpu.json)

## Fresh test results on HiPerGator

All 18 test shards completed on RTX PRO 6000 GPUs. The test has 96 supported papers, 16 native unanswerable papers, and 44 edit pairs, each evaluated across the same three checkpoints. Timings are per four-paper batch with the same uncached decoder and a 24-token cap. Margin controls and the blend report quality from replay. [Scores, strata, and paired comparisons](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-outcomes.json.gz)

| Reader | Supported F1 | Native abstention | Supported false abstention | First decision p50 / p95 | Complete generation p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 13.73 | 56.25% | 45.49% | 1,175 / 1,635 ms | 24.04 / 39.12 s |
| 32-query Flash | 28.86 | 68.75% | 27.78% | 1,184 / 1,647 ms | 22.99 / 39.37 s |
| 32-query Flash + joint probe | 28.86 | 68.75% | 27.78% | 1,182 / 1,649 ms | 22.99 / 39.36 s |
| Full Flash | 30.28 | 64.58% | 20.83% | 1,258 / 1,824 ms | 24.39 / 43.64 s |
| 32-query + shared margin | 26.99 | 72.92% | 30.90% | — | — |
| 32-query + per-checkpoint margin | 28.72 | 70.83% | 28.82% | — | — |
| 32-query + margin–probe blend | 27.26 | 77.08% | 31.25% | — | — |

The calibration-selected probe made zero overrides and missed the native recovery target. It met the F1 guardrail at the no-override operating point. Computing it added a median paired **0.034%** to first-decision latency with a 95% interval of **[−0.021%, +0.096%]**. The probe arm's first decision was **6.18% faster than full Flash [4.70%, 7.97%]**. Its supported F1 difference versus full Flash was **−1.41 [−4.99, +1.93]** points, and versus protected it was **+15.14 [9.72, 20.76]** points.

The evidence intervention changed a median of 129 tokens in each pair, with the sham edit a median of 158 tokens from the annotated support edit. The joint score ranked the removed view above the sham **51.52% [38.64%, 64.39%]** of the time with half credit for ties. The original first-token margin reached **70.08% [60.23%, 79.55%]** on the same pairs. The paired difference was **−18.56 percentage points [−31.06, −6.44]**, and the joint probe missed its evidence-sensitivity criterion. The direction in training was 79.57%. The very small optimization residual and the weak held-out result distinguish successful fitting from transfer to new papers. [Paired directions and length controls](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-controls.json)

The exact retrospective shared-cutoff sweep required **2.91 F1 points** for the standalone probe to reach the five-point recovery target, compared with **3.09** for the original margin. Both could recover at most two of 48 native paper-checkpoint outcomes, or **4.17 percentage points**, within two F1 points. Pooled test native AUC was **0.748 for the probe, 0.793 for the margin, and 0.897 for prompt length alone**. Fifteen of 16 native papers and 16 of 96 supported papers were clipped. Within that clipped stratum, AUC was **0.808, 0.785, and 0.652** respectively. Full-paper native inference rests on one paper. The geometry controls qualify the pooled native ranking, while the matched edit pairs hold token count fixed.

The frozen blend recovered **four additional native seed-paper outcomes across three distinct papers**, or **+8.33 percentage points [0.00, 18.75]** versus ordinary 32-query Flash. Supported F1 changed by **−1.60 points [−3.52, −0.25]**. It passed the five-point point estimate and missed both confidence guardrails. Three improved native papers give **3.61%** zero-recovery mass in the exact paper bootstrap, which accounts for the zero lower endpoint. Blend evidence direction was **63.64% [53.03%, 73.48%]**. [Locked blend replay](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-blend-summary.json)

![Fresh QASPER evidence sensitivity and measured first-decision latency](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-test.png)

Slurm accounting found a peak of two GPUs for this campaign under Bala and a shared peak of three for 42 seconds after an unrelated L4 job started. The controller released one of our shards and disabled new Bala submissions. The remaining test work used other eligible allocations. [Slurm accounting and release order](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-scheduling.json)

## Paired-only test readout

With native labels removed from the fitting objective, the prespecified secondary head ranked removal above sham **67.42% [56.82%, 77.27%]** on the same 44 held-out pairs. It gained **15.91 percentage points [6.82, 25.76]** against the joint probe. Its difference against the original marker was **−2.65 points [−14.39, +9.09]**. The selection was made on development before inspecting these test outcomes. The repeated joint score matched every original GPU test value exactly. [Paired-only results](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-paired-only-summary.json) · [Three GPU receipts](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-paired-only-outcomes.json.gz)

The paired-only calibration also selected no override. A mean-only one-point budget recovered one development outcome at **0.80 F1 points** of mean cost, with a **2.08-point** cost in one checkpoint, just above the locked two-point limit. In hindsight, a test cutoff recovered **three of 48 native outcomes**, or **6.25 percentage points**, for **0.58 F1 points**. Those outcomes came from just two independent papers. The exact test-panel frontier quantifies the opportunity for better calibration and still leaves the recovery gain unresolved on independent papers.

On 336 intact held-out states, folding the paired-only score into a single affine readout changed its output by at most **$7.15\times10^{-7}$** in FP32. This check used actual HPG hidden states. [Slurm submissions](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-paired-only-scheduling.json)

## How much batch work can early abstention save?

With the fixed four-request layout, synchronous decoding continues until every row has ended or hit the cap. A first-decision override replaces that row's original decode length with one step. For any batch that originally ran beyond one step, Lean verifies that the batch shortens exactly when the override covers every row tied for longest. Reconstruct each row's step count from the recorded output length and EOS status. The maxima agree with all 336 measured batch counts across the four timed arms. [Batch step theorem](SufficiencyProbe.lean) · [Replay code](../../scripts/analyze_kam_qasper_batch_exit.py)

Across 84 ordinary 32-query batches, the locked blend would save **412 of 3,659 request steps** but only **54 of 1,537 batch rounds (3.51%)**, with eleven shortened batches. An oracle that immediately abstains on every native-null row and preserves every supported response saves **65 batch rounds (4.23%)** across five batches. This is an upper bound on round savings from native-only overrides on the fixed layout. Early exits can save much more per-request work than batch rounds. These are replayed counts. Measured wall-clock latency is reported above. [Hash-checked batch replay](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-batch-exit.json)

## Why did the joint objective transfer poorly?

Replay eight mixtures on the training and calibration papers. Keep all views and seeds of each training paper together in one of six folds. Each held-out fold contains exactly one native paper. Refit feature centering, scaling, and the probe on the other five folds. Use the separate calibration papers for a second native AUC estimate. The analysis leaves the already locked readers and cutoffs in place. [Development-only mixture analysis](../../scripts/analyze_kam_qasper_probe_path.py) · [Fold IDs and numeric results](../../results/general_benchmarks_evidence_loss/qasper-sufficiency-objective-path.json)

| Weight on paired evidence | Native AUC on training papers | Omitted-pair evidence direction | Native AUC on separate calibration papers |
| ---: | ---: | ---: | ---: |
| 0% | 0.989 | 59.14% | 0.369 |
| 50% | 0.954 | 67.74% | 0.549 |
| 75% | 0.861 | 75.81% | 0.646 |
| 95% | 0.707 | 77.42% | 0.718 |
| 100% | 0.650 | 74.19% | 0.736 |

The native-only fit nearly separated its own six native papers and ranked the separate calibration panel below chance. Increasing the weight on evidence pairs improved native calibration ordering across this grid. At the equal mixture, the two unregularized component gradients had cosine **−0.497**. A pure step down either component's gradient would locally raise the other component's training loss. The training conflict and the independent AUC drop suggest that a few specific native examples pulled the shared readout away from a direction that transferred. The high-weight variants are development diagnostics, with no cutoff or test choice made from them.

Let \(G_n\) and \(G_p\) be the native and pair gradients and let \(\theta_s\) be the stationary point at pair weight \(s\). Changing the pair weight from \(s\) to \(t\) at the same standardized feature representation changes the gradient exactly by \((t-s)(G_p-G_n)\). The ridge certificate gives

\[
\|\theta_t-\theta_s\| \le \frac{|t-s|}{\lambda}\,\|(G_p-G_n)(\theta_s)\|.
\]

Implicit differentiation gives the local tangent \(-H_s^{-1}(G_p-G_n)(\theta_s)\), where \(H_s\) is the regularized Hessian. At the equal mixture the measured tangent norm was **1.421** per unit of mixture weight, compared with the conservative **3.662** certificate. It agreed with a central finite difference to **$6.33\times10^{-6}$** relative error. These quantities describe the fitted probe in standardized coordinates. [Lean gradient difference and perturbation bound](SufficiencyProbe.lean)

## Projection width diagnostic

The joint objective and the 32-dimensional projection can each limit transfer. Hold the checkpoints, evidence pairs, and pair-only objective fixed. Capture last-prompt hidden states from the 62 training and 16 independent calibration edit pairs. Reproduce the archived 32-dimensional training features within $2\times10^{-5}$ absolute error before interpreting any larger head. Compare the original projection, nested 128- and 512-dimensional projections, and all 4,096 coordinates. Estimate per-coordinate scales from the same intact training states. Common centering cancels in the paired differences. Divide each feature by its training scale, with the existing 0.1 floor, and multiply by $\sqrt{32/d}$ to control the dimensional scale of the ridge fit. Report the realized feature norms. After folding, every candidate is one affine score on the 4,096-coordinate hidden state. [Diagnostic runner and solver](../../scripts/diagnose_kam_qasper_projection_width.py) · [Exact fold proof](SufficiencyProbe.lean)

This is a development-only ablation. A wider probe advances only if it improves calibration evidence direction over 32 dimensions by at least five points, with a paired lower bound above zero and positive effects in at least two frozen checkpoints. Each candidate uses the same paper groups and optimizer tolerance. A passing calibration width motivates a separate held-out evidence test before a claim of generalization.

The archived 32-dimensional training features reproduced within **$4.77\times10^{-7}$**. On the 16 calibration edit pairs, the 32-, 128-, 512-, and 4,096-coordinate fits reached **62.50%, 70.83%, 68.75%, and 79.17%** evidence direction. Only the full-width probe passed the advancement rule, with **+16.67 points [4.17, 31.25]** over 32 dimensions and positive gains in all three checkpoints. Rounding the exported weights to FP32 preserved all 48 directions in calibration replay. The result identifies a projection-width effect on development. [Metrics and training norms](../../results/general_benchmarks_evidence_loss/qasper-projection-width-summary.json) · [Three capture receipts](../../results/general_benchmarks_evidence_loss/qasper-projection-width-receipts.json.gz) · [Locked candidate](../../results/general_benchmarks_evidence_loss/qasper-full-width-lock.json) · [Independent confirmation protocol](NQ_WIDE_PROBE_CONFIRMATION.md)

### What the full-width probe can learn

Let $x_i$ be a signed, standardized train difference and $a_i$ its loss weight. At stationarity, the ridge head satisfies

\[
w = \frac{1}{\lambda}\sum_i \frac{a_i}{1+\exp(\langle w,x_i\rangle)}x_i.
\]

Lean verifies the coefficient expression and that the head gives zero score to any difference orthogonal to all training features. Across 62 pairs and three checkpoints, the observed standardized training span had rank **186**. The median held-out difference had **25.63%** of its squared norm inside that span, with p10–p90 **19.43%–38.76%**. This measures observable geometry without assigning label relevance to the unused directions. The published FP32 weights changed any held-out score by at most **$3.51\times10^{-9}$** when input differences were projected onto the training span. Refitting only its orthonormal coordinates reproduced all 48 held-out directions. The result motivates adding distinct evidence interventions and measuring span overlap on fresh data. [Exact stationary representation](SufficiencyProbe.lean) · [Development replay](../../results/general_benchmarks_evidence_loss/qasper-training-span-summary.json) · [Replay script](../../scripts/analyze_kam_qasper_training_span.py)

### Distinct training papers versus repeated checkpoint presentations

At fixed budgets of 24 and 48 signed training presentations, compare exposing each chosen paper to all three checkpoints with exposing three times as many papers to one balanced checkpoint each. Use 40 paired permutations of the 62 fit papers. Fix coordinate scales, ridge, optimizer and the 16 calibration paper groups. Compare calibration edit direction and the fraction of standardized feature energy inside the selected training span. Bootstrap calibration papers after averaging the paired replay draws. This is a development allocation diagnostic conditional on one fit pool and three frozen checkpoints.

| Training presentations | All three checkpoints per paper | One balanced checkpoint per paper | Paired direction gain |
| ---: | ---: | ---: | ---: |
| 24 | 68.33% on 8 papers | 73.23% on 24 papers | +4.90 points [2.19, 7.55] |
| 48 | 72.34% on 16 papers | 75.94% on 48 papers | +3.59 points [0.63, 6.56] |

Held-out energy inside the fit span also increased by 0.47 and 0.63 points at the two budgets. Among distinct checkpoint pairs, the median cosine between standardized edits was **0.670** for the same paper and **0.016** for different papers. Lean verifies that exact repeated features contribute only their total weight to the gradient. The observed representations vary across checkpoints and retain substantial same-paper alignment. For future supervision, use the saved capture budget to cover more evidence interventions, and continue evaluating on all three frozen checkpoints. [Matched allocation results](../../results/general_benchmarks_evidence_loss/qasper-probe-allocation-summary.json) · [Replay code](../../scripts/analyze_kam_qasper_probe_allocation.py) · [Repeated-feature theorem](SufficiencyProbe.lean)

### Nonlinear kernels on the full hidden state

Keep the same 62 paper interventions, three checkpoint states per paper, and ridge-logistic fitting rule. Compare the affine score with a Gaussian radial kernel at the median training distance and a degree-two kernel that adds squared inner products. Standardize on the intact training states, match the signed Gram trace across arms, and keep one coefficient per training presentation. Compare directions on the same 16 separate QASPER calibration papers before choosing whether to advance to a frozen test. [Kernel representer theorem](https://is.mpg.de/ei/publications/1838) · [Development fit](../../scripts/fit_kam_kernel_sufficiency_probe.py)

| Score | Fit direction | Calibration direction | Correlation of calibration margins with affine |
| --- | ---: | ---: | ---: |
| Affine | 86.56% | 79.17% | 1.0000 |
| Gaussian radial | 89.25% | 79.17% | 0.9967 |
| Degree two | 90.86% | 79.17% | 0.9984 |

The three arms gave the same direction on every one of the 48 calibration presentations. Neither nonlinear arm reached the predeclared five-point gain with a positive lower confidence bound and positive gain in two checkpoints. The fit stayed in the 186-dimensional span of its signed training features. This is a development comparison with 16 independent papers. The improved training score gives no basis here to export the more expensive nonlinear score. [Machine-readable fits, feature pins, and kernel scaling](../../results/general_benchmarks_evidence_loss/qasper-kernel-sufficiency-development.json)

For a point kernel $k$, each feature difference contributes four entries to the Gram matrix. Lean verifies that expansion, its positive semidefiniteness, and prediction using the resulting signed training combinations. The squared-distance part of the radial kernel's linear expansion reduces to the inner product of the signed differences because the four point norms cancel. The measured alignment with the affine margins describes this development panel. [Signed kernel and distance proofs](SufficiencyProbe.lean)
