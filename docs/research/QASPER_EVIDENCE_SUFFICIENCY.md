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
