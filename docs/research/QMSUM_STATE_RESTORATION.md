# Can sixteen state directions restore older evidence?

The frozen 32K reader raises reference loss when its annotated
older evidence is erased. Putting its complete intact state back
at the prediction positions recovers the original readout exactly.
A rank-16 projection of the *same known state difference* fails to
restore the benefit on held meetings. The signed predictive
projection increases loss by **0.418 nats per token**
relative to the erased-state baseline.

| Restored state difference | Held gain (nats per reference token) | Captured squared state displacement |
| --- | ---: | ---: |
| Full intact state | +0.711 | 100% |
| Evidence PCA, rank 16 | −0.098 | 19.38% |
| Signed predictive basis, rank 16 | −0.418 | 9.86% |
| Matched-sham PCA, rank 16 | −0.073 | 18.90% |
| Random, rank 16 | +0.013 | 0.38% |

Positive gain means a lower reference loss than the erased
baseline. The signed predictive basis loses to random by
**0.431 [0.143, 0.719] nats per token** and to sham PCA by
**0.345 [0.058, 0.633]**. Intervals are simultaneous across the
registered pairs. Evidence PCA does not beat either control with
a confirmed gain. [Held paired comparisons](qmsum-state-restoration.json)

![Rank-16 evidence projections retain state displacement energy without restoring reference prediction benefit](../demo/qmsum-state-restoration.png)

## Frozen representation test

The rank-16 spaces are fit on 18 official training meeting groups,
six per domain, with equal group weights. Each training query has
an intact, annotated-erased and matched-sham-erased execution using
the same checkpoint, positions and target reference. Evidence PCA
uses the intact-minus-annotated-erased state; sham PCA uses the
intact-minus-sham-erased difference. The other trained basis uses
the reference-loss gradient crossed with the evidence displacement.
An orthogonal projector contracts only with the symmetric part
of that cross moment. The bottom eigendirections minimize its
signed rank-constrained first-order value on training examples.
[Lean cross-moment symmetry](EvidenceProjection.lean) ·
[Axiom audit](EvidenceProjection.audit)

The test reuses the 19 independently qualified QMSum test groups.
Each projection acts on the per-position intact-minus-erased
difference before the native vocabulary readout. The same known
difference is available in every condition, so the comparison tests
the rank and geometry of the update. This is a privileged
diagnostic because obtaining the intact paired state already
uses the full context. It does not train a deployed KAM writer.
Full restoration exactly reproduces the intact state, and the
unaltered intact, erased and sham baselines match the earlier
test scores.

The held results establish a failed width-16 projection for
these frozen bases and this full dose. They leave wider,
context-conditioned and differently learned representations open.
They also show why retaining more Euclidean state energy by
itself is insufficient evidence of useful older evidence.

HPG jobs 55197520, 55197674 and 55197733 seal the training
units, capture paired states and fit the bases. Jobs 55197903
and 55197904 score and aggregate held outcomes using 20,000
stratified paired draws. [Native evidence qualification](QMSUM_NATIVE_EVIDENCE.md)

[Follow-up dose and restricted-access diagnosis](QMSUM_ACCESS_AND_DOSE.md)
