# E337 | One teacher factor can dominate a fit

The frozen replay recovered the exact prior development endpoints for all 120 checkpoints. The execution receipt attests two model-tensor rebindings per checkpoint and zero maximum discrepancy on the original balanced fixture. An independent standard-library check authenticated the receipt and the 30 × 4 fit-age inventory. It recomputed the fit-level contrasts, covariance and rank arithmetic available in the safe receipt and the registered decisions. The check did not execute checkpoints or reconstruct bootstrap draws from private direction-level losses.

The new probe used 96 calibration directions and 192 disjoint assessment directions in the same original development universe, with all 16 cue worlds per direction. This gives 4,608 measured rows per checkpoint and 552,960 overall. The original held roles remained closed. The original failed release remains in force.

## Terminal teacher-arm comparisons

The two blocks refer to masks 3 and 12. Entries are means over the same five frozen training seeds. Intervals resample whole assessment directions with calibrations and checkpoint seeds fixed.

| Registered contrast | K4 block 0 | K4 block 1 | T1 block 0 | T1 block 1 |
|---|---:|---:|---:|---:|
| Positive diagonal − identity | +.08260 [.06744, .09983] | **+.28106 [.23800, .32591]** | **+.30852 [.27785, .34426]** | **+.34493 [.30783, .38705]** |
| Signed − positive diagonal | −.000003 | −.000426 | −.000209 | +.000579 |
| Joint affine − signed diagonal | +.00177 | +.00990 | +.02289 | +.03712 |
| Raw affine − unit affine | −.00260 | +.00154 | −.00075 | +.00105 |
| Absolute unit affine R² | .37412 [.36800, .37934] | .38415 [.36163, .40651] | .23824 [.23213, .24411] | .35885 [.34695, .37058] |

Bold marks the prespecified substantial gain of at least .10 block R², a positive interval lower bound and at least four favorable seeds. All three marked differences had five favorable signs. Each unmarked signed, mixing and normalization comparison missed the practical criterion. All raw-to-unit and other contrast intervals, the individual seeds and crossed seed sensitivities are in recomputed.safe.json.

The bias-only gains were .00024 and .00260 for K4, and .14433 and .09697 for T1. K4’s block-1 improvement came predominantly after adding per-coordinate slopes. T1 showed both an offset and a scale contribution. T1 block 0 improved substantially relative to identity but remained below the .25 absolute probe competence threshold. These statements compare calibrated predictions on the assessment panel. The direct error identity separately attributes fixed identity MSE to offset, scale mismatch and signed alignment deficit.

## Recovery within a seed

The actual normalized affine probe reached .25 for block 0 in two of five seeds and for block 1 in three of five in each architecture. **Zero seeds in either architecture reached .25 on both blocks in the same fit.** The average of the weaker block within each fit was .04809 for K4 and approximately zero for T1. Averaging by block across seeds combines runs that specialized in different factors. These joint statistics are descriptive summaries of the same receipt, without a new interval or model comparison claim.

Calibration-whitened covariance exposed several strong-first/weak-second spectra. The four examples below satisfy the descriptive cutoffs first singular value > .75 and second < .10. These strength cutoffs were not decision thresholds in E337.

| Architecture/block | Seed | First / second whitened singular value | Absolute unit affine R² |
|---|---:|---:|---:|
| K4 block 1 | 320031 | .9970 / .0904 | .4152 |
| K4 block 1 | 320047 | .9050 / .0953 | .3597 |
| T1 block 0 | 320087 | .7895 / .0301 | .2561 |
| T1 block 1 | 320031 | 1.0117 / .0683 | .4233 |

The singular values use a transform fit to calibration covariance and an assessment cross-covariance. They are not bounded canonical correlations of one common sample. The reported eigenvalue floors and ranks all recompute, and the safe signed 4×2 covariance matrices reproduce the raw singular pairs. The aggregate whitened singular values cannot be independently reconstructed because the receipt omits the calibration eigenspaces. Nine individual terminal blocks have less than 1% of teacher block Walsh energy and all three affine point estimates below .10. They lack per-fit upper intervals for a formal weak-signal decision. No architecture-level block has all affine interval uppers below .10.

All 120 fixed global RMS rescale controls passed with the penalty floor inactive. The maximum difference was 2.88214×10⁻¹³ against 2×10⁻⁶ allowed. Raw versus normalized fitted performance was effectively unchanged at the registered scale. This constrains a post-training radial-information explanation on these probes. The data leave effects of training-time normalization and optimizer competition open. True teacher features reached R² 1 under the identity control and approximately 1 under the affine probe. Unmodulated and crossed features scored 0 in the balanced affine assay.

## Conclusions and limits

The result supports a combination of mis-scaled coordinates and incomplete recovery of both factors within one fit. It gives no practically substantial evidence for sign reversal, mixed-coordinate rescue, or a raw-4D advantage over normalized features. Pre-head 32D probes exhibit similar specialization, so a pure final-head bottleneck has weak support. The observations do not identify the optimizer mechanism. Fixed-seed intervals characterize sensitivity to assessment directions, not sampling across training seeds or probe recalibration. The five-seed crossed intervals are supplementary, with few effective training replicates. All conclusions concern the registered synthetic feature assay.

Replay from this directory:

    python3 -B verify_safe_e337.py ../collected/development-telemetry.safe.json ../PROSPECTIVE_E337.md
