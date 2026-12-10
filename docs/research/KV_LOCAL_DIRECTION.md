# Does local value direction help choose a memory?

The earlier compact student recovered 2.2% of the longer-context
teacher's gain over pair attention. This comparison asks whether
the student lacked a useful view of what each record would do to
the model state. It adds the signed difference of two local
post-attention residuals before the MLP. Both residuals start from
the same visible incoming state. The student still uses a separate
short-context predictor, and each pair requires two local attention
contractions. The suffix runs used for scoring stay outside the
student. [Earlier compact student](KV_COMPACT_STUDENT.md)

## What the low-rank basis captures

We fit one uncentered principal basis per layer using only training
displacements. Sixteen directions keep **59.17%** of squared
displacement energy on those hosts and **16.64%** on distinct
calibration hosts. This energy statistic gives larger moves more
weight. The largest 1% of vectors contribute **52.6%** of training
energy and **52.8%** of calibration energy. For a typical nonzero
calibration pair, the learned projection retains **0.98%** of
its total energy, compared with **0.75%** for a random projection.
The means over pairs are **3.71%** and **0.78%**. In a separate
development diagnostic, fitting the basis to unit-length vectors
raises the mean pair retention to **4.81%** on calibration.
This change was assessed on geometry only.

Two displacements can have the same projection and the same
original norm while favoring opposite actions under a linear
readout. The Lean witness uses an observed coordinate and an
omitted coordinate with opposite signs. It also verifies that
positive norm rescaling preserves the sign of a fixed linear
readout. [Lean proof](LocalDirection.lean) · [Axiom audit](LocalDirection.audit)

Activation reconstruction is often paired with a downstream
prediction test. Here projection energy and the observed
next-token gain are separate measurements on the same displacement.
[OpenAI, Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093)

## Does the added direction improve prediction?

![Retained displacement energy by rank and paired selector gains on held web hosts](../demo/kv-local-direction.png)

On 23,040 held targets from 171 hosts, the learned rank-16 basis keeps **8.37%** of total displacement energy. The rotated basis keeps 0.79% before dose matching. We rescale the rotated coordinates to the actual retained principal-component norm on every example. All five rank-16 scorers have 2,625 parameters and use the same candidate features, update budget, coordinate standardization procedure and calibration-only attention-prior selection. Norm matching is applied before the fitted coordinate standardization.

| Long-teacher direction student vs | Gain (millionths of a nat/token) | Paired interval |
| --- | ---: | ---: |
| Pair attention | +14.84 | [−2.65, +33.27] |
| Rotated direction | +3.29 | [−13.17, +19.27] |
| Magnitude only | +2.27 | [−10.88, +15.23] |
| No added coordinates | −7.27 | [−21.01, +6.27] |
| Direction with short teacher | +9.72 | [−13.22, +31.16] |

The two primary intervals account for their joint comparison and resample whole web hosts. The remaining comparisons are secondary. The study misses its advance criterion, so this selector has no independent publisher result. Training outputs agree with the long teacher on roughly half of calibration pairs across the five arms.

A secondary geometry check fixes four-bin boundaries on training hosts and fits cell actions on calibration hosts. On the web panel, layering the leading principal coordinate onto attention bins raises the in-panel hindsight ceiling from **5.3% to 9.2%** of pointwise hindsight gain. The rotation gets **8.3%**. Applying the frozen principal-coordinate cell actions improves over the coarse cells, but their mean still trails raw pair attention. These coarse cell comparisons are descriptive and depend on the chosen bins.

The post-attention displacement passes a bitwise final-token substitution check. HPG jobs **55161930**, **55161931**, **55161932**, **55161981**, and **55161982** complete the capture, basis construction, fits, audit replay, and scoring outside Bala. The initial invalid checksum launch exited before checkpoint access. [Aggregate outcomes and learning traces](kv-local-direction-web.json) · [Projection and cell diagnostics](kv-local-direction-diagnostics.json)
