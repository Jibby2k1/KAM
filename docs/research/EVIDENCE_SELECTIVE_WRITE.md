# Learning what older evidence should write

The frozen decoder predicts worse on calibration when two older
keys are exposed directly to its last layer. A small learned
write from those same keys improves the point estimate in all
three seeds. Adding a conditional product or an explicit
wrong-evidence KL term has no confirmed benefit over its matched
control on this calibration. The experiment keeps the old-read
budget fixed and changes how the model learns to use the values.

| Seed | Raw two keys | Additive writer, ordinary NLL | Conditional writer, ordinary NLL |
| --- | ---: | ---: | ---: |
| 1101 | −0.836 | +0.929 | +1.187 |
| 1102 | −0.141 | +0.443 | +0.227 |
| 1103 | −3.643 | +1.518 | +1.267 |

Numbers are calibration gains over the untouched recent-only
model in millibits per byte. The learned-write point differences
are descriptive. This screen uses 128 disjoint development
hosts and 32,768 target bytes, and does not establish transfer.

![Calibration predictions and singular spectra of rank-16 evidence writers with matched training objectives](../demo/selective-write-learning.png)

## Matched architecture and objective

Freeze a recent-only decoder. Let e be the difference in the
last-layer attention output between two older keys and none,
h be the recent-only residual state, and P a fixed orthonormal
rank-16 basis. The additive writer changes h by W Pᵀe. The
conditional writer also multiplies each projected evidence
coordinate by 1 + tanh of the corresponding coordinate of Pᵀh
before applying W. Both train the same number of parameters
and start with W = 0. Both write exactly zero when there is
no evidence displacement. [Neutral start and mixed interaction](SelectiveWrite.lean)

Train on observed next tokens. In the selective objective,
pair the state with evidence from a different host and penalize
its KL divergence from the unchanged recent-only prediction.
This treats the frozen distribution as an anchor when the
memory is unrelated. The equally weighted shrinkage control
uses the same KL term on authentic evidence. At initialization
each KL term has zero first derivative. Locally it adds the
Fisher-weighted cost of moving the corresponding logits. This
changes later parameter updates while leaving the initial
ordinary-likelihood gradient intact.

Compared with plain NLL, the wrong-host objective gains only
**0.030** and **0.043 millibits per byte** for additive and
conditional writers, respectively, with simultaneous intervals
including zero. Its authentic scores also give a slightly
negative point contrast against the equally weighted shrinkage
control in both writers. The final wrong-host and ordinary-NLL
weight directions have cosine similarity **0.9984–0.9996**.
The conditional product misses its paired test against additive
under all three objectives. [All effects and spectra](evidence-selective-write-calibration.json)

## Predictive directions and ordinary value variance

For a linear write at zero initialization, the first variation
uses the cross moment E[g eᵀ], with g the terminal residual
gradient of next-token loss. The right singular vectors of
this moment define directions in evidence space. On 64
separate fitting hosts, select rank 16 by this gradient,
a whitened variant, uncentered PCA of the evidence, a random
orthonormal basis, or the gradient under shuffled evidence.
Apply the same 0.05 Frobenius-norm update using the genuine
fitting gradient restricted to each basis. [Finite gradient identity](WriteGradient.lean)

| Basis | Audit gradient energy across seeds | Actual one-step gain across seeds |
| --- | ---: | ---: |
| Predictive gradient | 94.2–96.7% | 0.067–0.179 millibits per byte |
| Uncentered PCA | 95.4–97.2% | 0.068–0.182 millibits per byte |
| Shuffled gradient | 93.7–95.7% | 0.068–0.180 millibits per byte |
| Random | 6.1–10.5% | 0.015–0.040 millibits per byte |
| Whitened gradient | 4.3–6.1% | 0.009–0.033 millibits per byte |

Predictive alignment finds a much stronger basis than chance.
PCA and the shuffled fit find essentially the same opportunity.
PCA gives a slightly larger realized improvement in all three
seeds, so the predictive basis misses its criterion for advancing
to a longer training run. This supports predictable low-rank
geometry of the evidence stream, with no demonstrated need for
label-aligned subspace selection in this recipient.
[Per-seed authentic and sham effects](evidence-write-subspace.json)

The ordinary writer fits use 128 training hosts excluded from
the preceding matched model continuations and 524,288 target
bytes per arm. HiPerGator jobs 55194919, 55194920 and 55195228
verify exact initial predictions, first-step gradients and the
matched calibration. Jobs 55195391 and 55195406 give the basis
probe and plot. All tests use fixed retrieval and one frozen
recipient family. They leave joint pretraining and new sources
as separate empirical claims.

[Why the budget screen advanced to parameter learning](MARGINAL_READ_TRANSFERS.md)

## Predictive adaptation and evidence content

A descriptive paired bootstrap for the additive ordinary-NLL
writer gives **+0.964 [+0.327, +1.684]** millibits per byte over
the frozen recent baseline and **+1.060 [+0.571, +1.608]** for
authentic over norm-matched wrong evidence. These are post hoc
contrasts on the calibration set. A matched learned recent-only
writer is the direct control for additional adaptation capacity.

Separating the gradient cross moment into the product of its
means and a centered covariance clarifies the first-step
results. A mean-only update, which is identical for authentic
and wrong evidence, gains **0.060–0.138 millibits per byte**.
A centered evidence-dependent update gains **0.054–0.107** on
authentic evidence and less under a wrong-host or norm-matched
replacement in every seed. The same-dose centered direction
whose basis was fitted on shuffled pairs has similar numbers.
This leaves both a shared corrective component and
example-dependent evidence effects in the recipient. It does
not establish that outcome-aligned basis fitting adds to PCA.

GPU job 55195708 reproduces the mean/covariance decomposition
on all three checkpoints. [Mean and centered effects by seed](evidence-write-centered.json) ·
[Formal decomposition](WriteGradient.lean)

[Equal-capacity context-only comparison and branch removal](SPLIT_EVIDENCE_WRITE.md)
