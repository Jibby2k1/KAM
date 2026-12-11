# What survives the writer's evidence projection?

The frozen reader's full states contain distinctions between aligned and
same-meeting alternate text. Low-rank projections retain some information
about which read was aligned, yet lose much of the information that
improves next-token prediction. This remains true when each projected
write and its full-state counterpart move the output distribution by
the same amount.

![A Lean-verified two-dimensional example, held paired probe accuracy, and the predictive gap at matched movement](../demo/qmsum-paired-geometry.png)

## How we isolated the projections

Reuse 15 QMSum fitting groups and 15 previously evaluated development groups
with 973 reference tokens. Each pair compares the state from reading the
aligned older span with the state from reading same-length sham text. Keep
the recent transcript, query, teacher-forced reference prefix and positions
fixed. The diagnostic starts from raw sham logits and adds the aligned
minus sham state change through the frozen vocabulary head. Repeat with the
state change projected into each fitted input basis and, separately,
into the writer's existing output basis.

All three input projections have 32 coordinates. The first uses PCA on
aligned-minus-recent state changes. The second uses PCA on
aligned-minus-sham changes. The third selects input axes from the fit-only
cross moment between paired differences and reference scores' gradients in
the fixed output span, then adds orthogonal PCA axes. Fit separate linear
paired probes within each representation, and train the corresponding
writers with the same 512 coefficients, output span, optimizer and 60
updates. The matched direct intervention rescales each raw and projected
pair of shifts to the smaller of the two predictive KL movements at each
token. The target does not choose the scale.

| Projection | Paired state energy kept | Probe pair ordering | Projected gain vs. raw at matched KL |
| --- | ---: | ---: | ---: |
| Aligned PCA | 23.6% | 63.0% [47.8%, 77.3%] | −0.167 [−0.231, −0.108] |
| Paired PCA | 22.5% | 64.2% [50.3%, 76.7%] | −0.161 [−0.221, −0.105] |
| Supervised input | 20.8% | 65.6% [55.3%, 75.4%] | −0.141 [−0.196, −0.089] |
| Fixed rank-16 output span | — | — | −0.230 [−0.306, −0.157] |

Intervals are paired 95% meeting bootstraps where a contrast is shown.
Predictive gains are nats per reference token. The full-state probe
orders **73.2% [63.3%, 82.7%]** of pairs. At full scale, the raw state
change gains **0.404 [0.249, 0.564]** over sham. The projected
fixed-output direction gains **−0.005 [−0.037, 0.026]** over sham.
The negative gaps at matched movement occur in all 15 meetings
for each projected direction.

Training the supervised-input writer improves fit loss over the original
PCA writer, while the difference in development reference loss is
**+0.003 [−0.008, 0.013]**. Its own aligned-versus-sham gain is
**−0.003 [−0.017, 0.011]**. None of the new writers clears the registered
development criteria. A probe's ability to recognize the aligned condition
does not establish that the writer knows which next-token probabilities
to change.

## How PCA can erase the entire useful distinction

Consider four equally likely points $(\pm1,\pm\epsilon)$ with
$0<\epsilon<1$, and let the read score be the vertical coordinate. For a
unit axis $(x,y)$, the retained variance is $x^2+\epsilon^2y^2$. The
maximizing axis is horizontal. It keeps $1/(1+\epsilon^2)$ of total
variance, which approaches 100% as $\epsilon$ tends to zero. Yet it
maps $(1,\epsilon)$ and $(1,-\epsilon)$ to the same point, even
though their read scores have opposite signs.

Lean verifies the variance optimum and a quantitative family with
arbitrarily high retained energy and complete loss of the paired read
score. The empirical projections here have modest retained energy.
The formal example explains why retained energy alone cannot certify
retained predictive distinctions. The experiment does not measure
the best possible input or output span of these ranks.
[Lean proof](VarianceAndEvidence.lean) · [Compiler and axiom audit](VarianceAndEvidence.audit.txt) ·
[Low-rank approximation background](https://econpapers.repec.org/article/sprpsycho/v_3a1_3ay_3a1936_3ai_3a3_3ap_3a211-218.htm)

Job 55204020 fits the projections and probes and scores the frozen
comparisons. This is a mechanistic study on one previously scored
QMSum development panel. It measures teacher-forced likelihood, with
external transfer of a learned writer and pretraining outside its scope.
[Aggregate results and training traces](qmsum-paired-geometry.json) ·
[Earlier objective comparison](QMSUM_ANCHORED_WRITER.md)
