# Using relevant evidence can still hurt prediction

The split writer predicts better with authentic evidence than
with the same amount of wrong evidence. It predicts better
still when its evidence branch is turned off. This isolates
a real response to retrieved content and a negative contribution
to the final ordinary next-token score in the same fitted model.

| Writer and comparison | Gain (millibits per byte) | Paired 95% |
| --- | ---: | ---: |
| Evidence-only over context-only | −3.820 | [−6.086, −1.724] |
| Split over context-only | −1.317 | [−3.256, +0.533] |
| Evidence-only, authentic over norm-matched wrong | +6.975 | [+4.513, +9.625] |
| Split, authentic over norm-matched wrong | +2.777 | [+0.904, +4.894] |
| Evidence-only, authentic over no evidence | −2.541 | [−3.991, −1.042] |
| Split, authentic over no evidence | −1.661 | [−2.919, −0.393] |

A positive value favors the first condition named. In every seed
the split writer loses when authentic evidence is enabled versus
its own context branch alone. The context-only writer gives
identical predictions when its unused evidence input changes.
The evidence-only writer recovers the untouched recent model
when its branch is removed. Neither memory-dependent writer
passes the registered transfer gate against the context-only
control. [All controls and training curves](evidence-write-split.json)

![Matched writer trajectories and effect of using authentic, wrong, or zero evidence](../demo/split-write-ablation.png)

## Distinguishing extra capacity from useful retrieval

The frozen recent decoder supplies a residual state and a fixed
two-key older-read displacement. The context-only writer uses
16 features of the recent residual. The evidence-only arm uses
16 features of the read; the split arm uses eight of each.
The read features are centered and standardized on fitting
hosts. Each writer learns the same 3,072 weights and starts
with exactly the untouched predictions. Each arm sees the
same 524,288 target bytes and takes the same 256 optimizer
steps. The calibration set uses 128 separate hosts and
32,768 target bytes. The last checkpoint defines the decision.
The trajectories are descriptive. The earlier unnormalized
additive writer and this standardized, capacity-matched screen
are different fitting setups.

HPG jobs 55195983 and 55196011 reproduce the training and
post-training branch removal. CPU analysis 55196221 resamples
hosts and paired seeds with 20,000 draws.

## Can a less redundant evidence representation repair it?

A second experiment fits on another 128 hosts and audits 128
other hosts, from unused groups in the fitting archive. The
context dimension, read count, and number of supervised write
parameters stay fixed. One condition subtracts the projected
evidence predicted by the same eight context coordinates
already fed to the writer. At read-enabled inputs this is
an invertible change of coordinates, and a direct output
parity test verifies it. A separate full-state predictor uses
the whole recent residual to estimate the redundant part.
An equally sized control learns that predictor from shuffled
host-evidence pairs.

The full-state residual reduces the measured context–evidence
cross-covariance norm by **12.5–14.3×** on the audit hosts
(compared with raw split). It still loses **3.798
[−6.046, −1.550] millibits per byte** against context-only.
The same-span reparameterization differs from the raw split by
**−0.268 [−2.516, +1.980] millibits per byte**. Neither
variant passes its registered gate. The input-dependent ridge
predictors are fixed after fit, and add preprocessing parameters
in the full-state and shuffled arms. The 3,072 supervised
writer parameters remain matched. This tests redundancy in the
specified representation, while leaving predictive evidence
utility to the next-token score.

[Residualization results and geometry](evidence-write-innovation.json) ·
[Formal same-span identity and residual proof](EvidenceInnovation.lean) ·
[Lean audit](EvidenceInnovation.audit)

GPU job 55196334 and paired simultaneous analysis 55196857
verify the locked residualization comparisons. No held publisher
panels were opened for either writer screen.

[Earlier learned write and gradient-alignment studies](EVIDENCE_SELECTIVE_WRITE.md)
