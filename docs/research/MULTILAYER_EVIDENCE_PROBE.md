# Is evidence easier to read across layers at the same feature width?

The 4,096-coordinate final-state probe transferred to controlled evidence removals in Natural Questions. The same score recovered only one additional abstention on the native test. Earlier layers could preserve evidence that the final state compresses. Compare layer access with an equal-width, equal-parameter final-state head on held-out evidence edits. [Frozen full-width transfer](NQ_WIDE_PROBE_CONFIRMATION.md) · [Native threshold results](NQ_NATIVE_CAPACITY.md)

| Element | Frozen comparison |
| --- | --- |
| Final-only arm | 512 fixed Rademacher projections of the normalized final state |
| Distributed arm | 128 projections each from the outputs of layers 8, 16 and 24 and the normalized final state |
| Matching | The final 128 projections are identical in both arms. The other three projection matrices are reused on the final state in the final-only arm. |
| Fit | The same affine ridge-logistic objective over removed-minus-sham features, with feature scale calculated on intact training inputs |
| Training and calibration | 62 paired QASPER training papers and 16 disjoint QASPER calibration papers |
| Test | 44 separate QASPER evidence-edit papers and 56 independently frozen Natural Questions witness-edit articles |
| Attention policies | Fit on the 32-query Flash window. Test the same weights with that window and with full Flash. |
| Checkpoints | All three frozen Llama adapters, 731201, 731211 and 731221 |
| Comparators | The frozen full-state affine probe and the original first-token abstention margin |

The fit job reads training and calibration only. A dependent CPU job writes the frozen readout before either test runs. Score a pair as correct when the evidence-removed view has the larger abstention score. Give ties half credit. Measure the paired gain over final-only, with an article bootstrap conditional on the three checkpoints. Each corpus independently requires at least five points, a positive lower 95% bound and a positive gain in at least two seeds on the 32-query reader. Use full Flash to compare where evidence is available under the two readers. A result on these edits does not measure a threshold on naturally unanswerable questions.

[Input and projection commitments](../../results/general_benchmarks_evidence_loss/multilayer-evidence-manifest.json) · [Fit and evaluation source](../../scripts/eval_kam_multilayer_evidence_probe.py)

## Held-out HiPerGator results

The locked heads scored **72.92%** final-only and **77.08%** distributed on the 16 QASPER calibration pairs. The CPU choice receipt predates both test stages. The article intervals below condition on the same three frozen checkpoints. [Locked coefficients](../../results/general_benchmarks_evidence_loss/multilayer-probe-choice.json) · [Fit receipts](../../results/general_benchmarks_evidence_loss/multilayer-fit-outcomes.json.gz)

| Held-out paired edits | Attention policy | Original margin | Full final state | Final 512 | Distributed 512 | Distributed minus final |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QASPER, 44 papers | 32-query Flash | 70.08% | 76.52% | 81.06% | 81.82% | +0.76 pp [−4.55, 6.06] |
| Natural Questions, 56 articles | 32-query Flash | 66.96% | 82.14% | 79.17% | 84.52% | +5.36 pp [−1.19, 12.50] |
| QASPER, 44 papers | Full Flash | 71.21% | 73.48% | 76.52% | 80.30% | +3.79 pp [−3.03, 11.36] |
| Natural Questions, 56 articles | Full Flash | 71.13% | 80.95% | 83.33% | 85.71% | +2.38 pp [−4.17, 9.52] |

The 32-query result missed the predeclared practical threshold on QASPER and missed the positive interval condition on Natural Questions. The Natural Questions contrast was +7.14, +8.93 and 0.00 points by checkpoint. The equal-width comparison leaves a useful diagnostic gap between what an earlier state contains and what later layers use. Test that gap by swapping real states while leaving the weights frozen. [State-exchange protocol](EVIDENCE_STATE_SWAPS.md) · [Numeric results](../../results/general_benchmarks_evidence_loss/multilayer-evidence-summary.json) · [Original scoring receipts](../../results/general_benchmarks_evidence_loss/multilayer-evidence-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/multilayer-evidence-scheduling.txt)
