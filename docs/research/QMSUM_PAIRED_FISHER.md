# Does an optimizer benefit from knowing which evidence changed?

**Ordinary Fisher was the stronger step.** On 15 previously scored QMSum development meetings, giving changes in evidence response a lower cost improved the first step over KL-matched Adam. At the same fitting movement it fell behind ordinary Fisher and a control that shuffled the evidence pairings. The result covers one step of a 33-parameter readout on a frozen model.

![Fisher steps with equal fitting KL move monitor predictions different distances. Weighted Fisher beats matched Adam, then trails both ordinary Fisher and shuffled paired Fisher.](../demo/qmsum-paired-fisher.png)

## What the two kinds of movement mean

Suppose a model starts by assigning a proposed answer 50% probability with either of two evidence excerpts. An update could move both predictions to 70%, or move one to 70% and the other to 30%. Both updates change the evidence-conditional predictions by the same average KL. Only the second changes which evidence excerpt the prediction favors.

Let \(E\) be the randomly selected evidence variant and \(Y\) the predicted token. Apply the KL chain rule to the paired distribution with the old model on the left.

\[
 D_{\rm KL}(P_{\rm old}(E,Y)\|P_{\rm new}(E,Y))
 = D_{\rm KL}(P_{\rm old}(Y)\|P_{\rm new}(Y))
 + \mathbb E_{Y\sim P_{\rm old}}D_{\rm KL}(P_{\rm old}(E\mid Y)\|P_{\rm new}(E\mid Y)).
\]

The first term tracks shared prediction drift after the excerpt identity is hidden. The second tracks changes in the relation between evidence and prediction. At zero displacement, their Hessians add to the paired model Fisher. The variance identity underlying this split and the balanced Bernoulli case compile in Lean with standard axioms. The direction of the change still comes from supervised loss. Both an accurate evidence response and its reversal can have the same KL. [Lean proof](PairedEvidenceFisher.lean) · [Axiom audit](qmsum-paired-fisher-lean.txt) · [Statistical precedent](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1982.tb01203.x)

## Matched one-step replay

Start at zero gate weights, which applies half of the frozen reader's original evidence residual. Use the previous gate's 32 fixed features and one intercept. All candidates use the same gradient of aligned reference-token loss over **1,163 tokens in 15 fitting meetings**. A Fisher solve replaces Adam's elementwise second-moment scaling. The weighted candidate prices the evidence-response curvature at a quarter of the shared curvature. The shuffled candidate retains each evidence endpoint exactly and rotates the sham counterparts across meetings only when computing curvature. Both keep the supervised gradient and total-Fisher component fixed. All three Fisher directions share the same damping. Scale the four candidates to **0.100 millinats of exact full-vocabulary fitting KL per position**. Secondary steps at 0.010 and 1.000 use the same rules.

| Control | Weighted Fisher gain in aligned log loss | Paired 95% interval |
| --- | ---: | ---: |
| KL-matched Adam | +5.150 | [+3.514, +7.020] |
| Ordinary paired Fisher | −0.482 | [−0.700, −0.270] |
| Weighted Fisher with shuffled pairs | −0.355 | [−0.530, −0.179] |

Gains are millinats per reference token, averaged equally across **15 reused monitor meetings with 973 reference tokens**. Intervals resample meetings within domains. The aligned-minus-sham performance contrast also shrank relative to ordinary Fisher by **0.312 [0.156, 0.486] millinats per token**. Weighted Fisher slightly reduced sham KL. All three step scales failed the registered advancement rule. The fitting role selected full-strength use of the reader's native evidence direction from the constant grid, and that control had the lowest absolute aligned monitor loss. It moves much farther than the one-step candidates and serves as a check on whether the learned gate is useful. [Aggregate results](qmsum-paired-fisher.json) · [Earlier residual-gate study](QMSUM_NATIVE_DIRECTION_BYPASS.md)

## Why the weighted step lost

Fitting KL was equal by construction, but monitor KL ranged from 0.058 millinats for Adam to 0.093 for ordinary Fisher. A post hoc replay kept each fitted direction fixed and rescaled all of them to 0.057754 millinats of exact, meeting-weighted monitor KL. The weighted metric now spent **13.73%** of its movement on the evidence response, versus **13.18%** for ordinary Fisher. That shift still came with an aligned-loss deficit of **0.205 [0.040, 0.362] millinats per token**. The deficit versus shuffled pairs was **0.139 [−0.001, 0.271]**. The extra movement in the evidence-response term did not improve the reference predictions. This rescaling uses the monitor predictions and is diagnostic only.

HPG jobs **55250031** and **55250431** finished with exit `0:0`, each on one non-Bala RTX PRO 6000. The fixtures verified the analytic curvature against automatic differentiation and checked the exact finite-KL decomposition. This replay used the QMSum monitor and left MeetingBank untouched. The evidence substitution leaves the target text fixed. A fact swap that flips the correct answer would test a different mechanism. The readout and evidence contrasts are too narrow to support an architectural or pretraining claim.
