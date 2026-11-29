# Do the bounded response windows also help on HotpotQA?

Keep the same three frozen balanced-generation checkpoints. On the existing 256-question 8K held-out HotpotQA split, compare all-protected attention, the 32- and 256-query Flash tails, and full Flash. The evaluation shard, question order, answer-choice order, linked status and renderings are frozen from the original evidence objective experiment. Audit disjoint IDs from both stages of the adapter's evidence training. Run the normal B2 two-label reader on the same token buffers. [Frozen HotpotQA protocol](EVIDENCE_LOSS.md) · [Native free generation](RESPONSE_TAIL_FLASH.md#completed-matched-hpg-results)

The primary outcome is mirrored retrieval accuracy for the 32-query window versus protected. Require at least five points of gain, a positive paired family-bootstrap lower 95% bound and at least two positive seeds. Report mirrored accuracy, exact success in both orders, and the signed margin, with linked and unlinked results separately. A mirrored win supports transfer to this independent dataset and response format. The original lexical control showed that this diagnostic can reward surface cues. [Known lexical control](ENDPOINT_SHORTCUT_BASELINE.md) · [HPG transfer runner](../../scripts/eval_kam_response_window_hotpot.py)

## Completed 8K HotpotQA comparison

| Reader | Mirrored overall | Mirrored linked | Mirrored unlinked | Both orders correct |
| --- | ---: | ---: | ---: | ---: |
| Protected | 67.19% | 59.90% | 74.48% | 26.17% |
| 32-query Flash | 71.35% | 66.41% | 76.30% | 19.53% |
| 256-query Flash | 71.22% | 63.80% | 78.65% | 12.24% |
| Full Flash | 76.69% | 67.71% | 85.68% | 29.56% |

The 32-query mirrored gain was **4.17 points [0.65, 7.81]**, with all three seeds positive. It missed the prespecified +5-point effect. The linked gain was +6.51 points [1.04, 11.72] and the unlinked gain +1.82 [−3.13, 6.77]. Both bounded windows reduced accuracy when both individual orders had to be correct. The matched results show a smaller and metric-sensitive benefit on HotpotQA than the MuSiQue open-answer result. A fixed offset chosen on separate questions raised the 256-query both-orders score to 39.71%, close to calibrated protected at 39.19%. Mirrored scores were unchanged. [Paired results](../../results/general_benchmarks_evidence_loss/response-window-hotpot-summary.json) · [21 numeric receipts](../../results/general_benchmarks_evidence_loss/response-window-hotpot-outcomes.json.gz) · [Calibration results](RESPONSE_WINDOW_ANSWER_ORDER.md#held-out-calibration-result)
