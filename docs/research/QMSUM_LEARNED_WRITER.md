# Learning a low-rank evidence write on QMSum

Fisher-based parameter updates lower held-out reference loss across four
matched architectures after 20 updates. The additive writer also beats the
context-only writer under Adam. A same-budget sham yields nearly the same
score, and the unmodified reader using the retrieved text does better than
the additive writer under Adam. Neither learned architecture passes its
evidence-use gate.

## Matched design

The frozen 32K Mistral sees the final 512 transcript tokens and the question.
A query-only token BM25 pass selects four 128-token blocks from the older
transcript. The sham selects four different, nonoverlapping blocks. Annotated
spans and reference tokens play no part in retrieval. Each writer uses the
same 512 trained coefficients and the same fixed rank-16 output basis.
The comparison includes context-only, evidence-only, additive context plus
evidence, and a coordinate-product interaction. Zeroing the evidence
features leaves the context branch intact.

Training uses 15 official QMSum training-archive groups. The held
commissioning panel uses 15 other groups and 973 teacher-forced reference
tokens. Both roles have five groups per domain and exclude prior basis and
strength fitting groups. Official validation and test remain outside this
comparison. On the commissioning groups, retrieval covers 19.4% of the
annotated evidence tokens on average. The sham covers 6.5% and overlaps
annotated evidence in 7 of 15 groups, compared with 11 of 15 for BM25.
The sham tests alternate content at the same budget. Its coverage limits
interpretation as a completely evidence-free negative. Selection and
paired bootstrap use whole meeting groups.

![Fisher improves all four writers at equal update count. The nonlinear interaction loses to the additive writer and sham contrasts remain uncertain.](../demo/qmsum-learned-writer.png)

## Which changes helped?

| Registered Adam comparison | Gain (nats per reference token) | Paired 95% |
| --- | ---: | ---: |
| Additive split vs. context-only | +0.085 | [0.062, 0.110] |
| Additive split vs. unmodified reader with automatic retrieval | −0.158 | [−0.272, −0.048] |
| Additive split vs. its own same-budget sham | +0.004 | [−0.018, 0.027] |
| Additive split vs. branch removed | +0.102 | [0.084, 0.121] |
| Interaction vs. additive split | −0.064 | [−0.081, −0.049] |

| Optimizer comparison at 20 updates | Fisher gain over Adam | Fisher gain over Euclidean descent |
| --- | ---: | ---: |
| Context-only | +0.267 [0.181, 0.361] | +0.357 [0.261, 0.459] |
| Evidence-only | +0.225 [0.122, 0.323] | +0.402 [0.286, 0.516] |
| Additive split | +0.225 [0.092, 0.353] | +0.388 [0.240, 0.529] |
| Interaction | +0.217 [0.125, 0.317] | +0.325 [0.225, 0.430] |

Optimizer arms share the same features, initialization and objective.
Fisher and Euclidean descent use the same line search. Adam uses a fixed
learning rate of 0.03. Fisher uses 50–160 forward evaluations per arm
versus 21 for Adam and 41 for Euclidean descent, plus curvature solves.
The comparison holds update count fixed and does not establish a
compute-matched advantage.

The exploratory comparisons show that Fisher's improvement does not
resolve evidence specificity. The Fisher evidence-only writer beats its
branch-off counterpart by **0.428 [0.310, 0.546]**. Its authentic advantage
over the sham is **−0.011 [−0.109, 0.096]**. Its advantage over the
unmodified automatic reader is **+0.088 [−0.068, 0.239]**. A write can
help simply because it is on, even if the particular content it reads
makes little detectable difference.

## Does Fisher learn a better direction at the same predictive movement?

A follow-up on the already opened 15 groups rescales both trained writes
separately at each reference position to the smaller of their original
predictive KL distances from the recent-only reader. Only the predicted
distributions choose the scale. The comparison holds output movement
fixed and isolates how the writes direct it toward the reference token.

| Matched-KL Fisher gain over Adam | Nats per reference token | Paired 95% |
| --- | ---: | ---: |
| Context-only | +0.030 | [0.016, 0.046] |
| Evidence-only | +0.004 | [−0.017, 0.023] |
| Additive split | +0.007 | [−0.006, 0.020] |
| Interaction | +0.018 | [0.001, 0.039] |

Most of the original gap disappears under this restraint. The
context-only writer retains the clearest directional advantage.
The evidence-only and additive directions remain unresolved, so
the equal-update gains provide limited evidence of better evidence
directions. This analysis is exploratory and does not match the
resource cost of training. [Matched-KL aggregate](qmsum-learned-writer-matched-kl.json)

## What the information geometry measures

For frozen features $f$, vocabulary readout $B$, and writer parameters
$A$, the logits are $z_0+BAf$. The reference log-loss Hessian in a
parameter direction $U$ is the average
$\operatorname{Var}_{p}(BUf)$, where $p$ is the current next-token
distribution. This is the local curvature of predictive KL. It gives
zero cost to adding the same number to every logit, since the
probabilities remain identical. Damped Fisher descent uses this
geometry to choose a parameter direction. The representation family
stays fixed.

For an ideal decoder, the expected decrease in log loss from seeing
additional encoded evidence is the conditional mutual information
between that evidence and the next token given recent context. For
fitted models, the gain also includes a difference in prediction
errors relative to the two ideal decoders. The Lean proof checks the
finite log-score identity and the Fisher quadratic form's
nonnegativity and invariance to a uniform logit shift. It gives
no empirical gain or generalization guarantee.
[Lean proof](PredictiveWriteInformation.lean) ·
[Compiler and axiom receipt](PredictiveWriteInformation.audit.txt) ·
[What happens when two reads collide](ANCHORED_EVIDENCE_OBJECTIVE.md) ·
[Information Bottleneck](https://arxiv.org/abs/physics/0004057) ·
[Information-Geometric Optimization](https://www.jmlr.org/papers/v18/14-467.html)

The aggregate has prespecified results for all arms and interventions
plus explicitly exploratory Fisher sham comparisons. This is a frozen
writer commissioning study on one archive. Its metrics concern
reference likelihood, and leave generated-summary quality, external
transfer and ordinary language-model pretraining unmeasured.
[Registered aggregate](qmsum-learned-writer.json) ·
[Exploratory aggregate](qmsum-learned-writer-exploratory.json) ·
[Earlier privileged-write trust region](QMSUM_PREDICTIVE_TRUST_REGION.md)

HiPerGator jobs 55200855, 55201194, 55201258, 55201327 and 55201328
prepared the tapes, captured the fitting features, fit the writers,
captured the held features and scored the intervention. Job 55201936
ran the matched-KL replay.
