# Can a calibrated abstention decision recover intact answers?

Balanced supervision improved exact-diagnostic joint correctness and missed intact EM preservation. Keep those fitted weights fixed. Test a threshold on the first abstention token's logit lead over the best alternative, with one shared threshold across the three protected seeds. If the lead meets the threshold, emit the canonical abstention. Otherwise mask only that token for the first generation step and continue with the original greedy decode and 24-token cap. Measure the actual alternate strings for exact answer and rejection using the existing scorer. [Direct-generation result](ANSWER_ABSTENTION_FIT.md#held-out-matched-hpg-results)

Use 48 original native training-release pairs that are disjoint from the 54 supervised fitting pairs in question ID, relation family and annotated supporting identities. They are also disjoint in ID and relation family from the existing native and exact test panels. Use 24 examples per depth. Choose the threshold from −2, 0, 1, 2, 4, 6, 8 and 10 on this development set by highest joint exact correctness, then higher intact EM, then higher threshold. Select one threshold before using any test outcomes. The conditional generation and score are both available at inference. The exact abstention word remains part of the task format.

Measure clean exact-deletion and published native results at 8K. The primary is native protected joint correctness at least five points above ordinary balanced generation with a positive paired lower 95% bound and at least two positive seeds. The intact EM lower bound versus answer-only must exceed −5 points. Also report false rejection, edited rejection and unsupported exact gold emission. Reuse frozen ordinary greedy scores for the prespecified comparators and revalidate their fingerprints. The measured threshold applies only to this readout, prompt and dataset split.

The HPG preparation job passed all disjointness gates. The public audit preserves the fixture hashes and depth counts. [Calibration split audit](../../results/general_benchmarks_evidence_loss/abstention-calibration-manifest.json)

A descriptive replay diagnoses the remaining limit after the frozen test decision. Report the share whose alternate answers the intact question, the share individually solvable with some cutoff, and the largest share solvable by one common cutoff across the three seeds. The exact shared ceiling enumerates the observed leads and one point above the maximum. It reports the attainable rate only and leaves development selection unchanged. The three ceilings expose failures in generation, within-pair ordering and threshold sharing respectively. [Lean characterization](AbstentionThreshold.lean)

## Frozen development choice

The 48-question development set yielded 0.69% joint exact success (one of 144 paired seed-question outcomes) at every cutoff. The prespecified tie-break selected +10 logits. It had 5.56% intact exact match and 0.69% incomplete rejection. Different thresholds substantially changed abstention without solving more pairs. The held-out evaluation uses +10 as frozen. [Exact choice and grid results](../../results/general_benchmarks_evidence_loss/abstention-threshold-choice.json) · [Numeric development receipts](../../results/general_benchmarks_evidence_loss/abstention-threshold-dev-outcomes.json.gz)

## Held-out HPG results

| 8K protected panel | Ordinary balanced joint | Frozen cutoff joint | Intact EM, ordinary → cutoff | Incomplete exact rejection, ordinary → cutoff |
| --- | ---: | ---: | ---: | ---: |
| Native 116 pairs | 3.45% | 0.00% | 6.32% → 12.64% | 83.62% → 0.57% |
| Clean deletion 36 pairs | 7.41% | 0.00% | 25.93% → 39.81% | 67.59% → 0.00% |

The native joint change was **−3.45 points [−5.88, −1.42]**, with all three seeds negative. Intact EM versus the answer-only control improved by 1.15 points [−2.50, 5.01] and cleared its own guardrail. Joint correction failed. The test choice remains the one frozen from the independent development set.

The exact retrospective native ceiling for any shared cutoff was **4.89%** joint. Allowing a separate cutoff for every seed-question outcome raises the ceiling to **9.20%**, and the alternate decoder's own intact EM limits it to **12.64%**. The clean deletion panel's corresponding ceilings were 8.33%, 27.78% and 39.81%. These ceilings use test labels only to diagnose this decoder and score. They show that tuning a shared first-token cutoff could never supply the predeclared +5-point native gain over 3.45%. [Full matched outcomes](../../results/general_benchmarks_evidence_loss/abstention-threshold-summary.json) · [Numeric provenance](../../results/general_benchmarks_evidence_loss/abstention-threshold-outcomes.json.gz) · [Exact ceiling proof](AbstentionThreshold.lean)
