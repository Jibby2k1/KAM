# How much of the HotpotQA order loss comes from A/B slot preference?

Use the older 128-question HotpotQA panel as development data. Its question IDs, relation-family identifiers and annotated source IDs are disjoint from the 256-question test. Run the same three balanced checkpoints and four inference policies on the exact 8K development prompts. For each checkpoint and policy, take the median of the paired B-minus-A logit centers over the 128 development questions. The fit uses paired scores and no correct-answer labels. Publish the offsets and development hashes before computing any calibrated test score. [Independent test and raw order gap](RESPONSE_WINDOW_HOTPOT_TRANSFER.md) · [Prior offset method](SINGLE_PRESENTATION_CALIBRATION.md) · [Answer-order proof](AnswerOrder.lean)

At test time subtract the single offset from either order's score. Test average single-presentation accuracy, both-orders accuracy and mirrored accuracy. The mirrored score must remain exactly unchanged. The primary comparison measures both-orders gain for the 256-query window against its uncalibrated score. Require at least five points, a positive paired family-bootstrap lower bound and two positive seeds. Report the calibrated comparison with protected and full Flash, linked and unlinked results, and the observed offsets. The diagnostic addresses an output-format effect within the already frozen test rather than using the offset to claim additional evidence recovery.

## Locked offsets

All 12 completed development runs passed the disjointness and checkpoint checks. The frozen file records one median offset per checkpoint and reader. [Frozen offsets and hashes](../../results/general_benchmarks_evidence_loss/response-window-offset-choice.json) · [21 numeric development receipts](../../results/general_benchmarks_evidence_loss/response-window-offset-dev-outcomes.json.gz)

## Held-out calibration result

The 256-query window improved from **12.24% to 39.71%** correct in both orders after calibrating, a **27.47-point** gain [23.83, 31.25] with all three seeds positive. It passed the locked threshold. Single-presentation accuracy rose from 54.75% to 65.17% [7.94, 12.89 points]. The common shift canceled in every mirrored comparison. [Numeric summary](../../results/general_benchmarks_evidence_loss/response-window-offset-summary.json) · [33 numeric receipts](../../results/general_benchmarks_evidence_loss/response-window-offset-outcomes.json.gz) · [Reproduction script](../../scripts/summarize_kam_response_order_offset.py)

| Reader | Single presentation, raw → calibrated | Both orders, raw → calibrated | Mirrored, raw and calibrated |
| --- | ---: | ---: | ---: |
| Protected | 59.70% → 61.91% | 26.17% → 39.19% | 67.19% |
| 32-query Flash | 57.81% → 63.35% | 19.53% → 37.63% | 71.35% |
| 256-query Flash | 54.75% → 65.17% | 12.24% → 39.71% | 71.22% |
| Full Flash | 61.72% → 71.55% | 29.56% → 51.04% | 76.69% |

Compared with calibrated protected attention, the 256-query reader was +0.52 points [−4.04, 4.95] for both orders and +3.26 [0.20, 6.32] for a single presentation. The both-orders differences were −1.30 points [−7.29, 4.69] with linked evidence and +2.34 [−4.17, 8.85] with unlinked evidence. Flash led on all three calibrated metrics. The removable slot preference explains much of the raw disagreement between one- and two-presentation measures. Evidence use still requires separate interventions and open-answer transfer.
