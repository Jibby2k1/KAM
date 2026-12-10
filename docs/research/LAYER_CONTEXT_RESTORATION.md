# Where does the model use older context?

On two audit-report collections, allowing only the middle and late
layers to read the older text recovers **82.4%** and **77.9%**
of full-context improvement in ordinary next-token prediction.
The middle group alone makes a repeatable content-specific
contribution. Early-only access sharply raises loss and moves the
final state much farther than joint access. We intervened on the
frozen native model, using no learned memory head.

![Restoration gains and final-state changes by layer group](../demo/layer-restoration-geometry.png)

## Ordinary prediction

These are full-vocabulary log-loss gains over the short native
model, in nats/token. Each panel contains 8,192 targets.

| Layers that can see older text | Canada | UK National Audit Office |
| --- | ---: | ---: |
| Early, 1–8 | −2.39422 | −2.77049 |
| Middle, 9–16 | +0.16308 | +0.11026 |
| Late, 17–24 | +0.10455 | +0.09650 |
| Middle and late, 9–24 | +0.36397 | +0.26822 |
| All 24 layers | +0.44177 | +0.34452 |

Early-only access is an intervention on a stack trained with
access at every layer. Its large cost measures this particular
configuration. It leaves the role of early layers in the intact
stack open. Their output reaches downstream layers even if those
layers lack direct access to older tokens.

## Prediction from the correct passage

For each recipient, take the set of tokens absent from both the
intact older prefix and the same-report replacement. Measure the
model’s next-token loss conditional on this common unseen set.
This retains 1,733 Canadian and 1,967 UK targets. The comparison
differs from the [three-prefix absence experiment](MATCHED_PREFIX_ABSENCE.md)
by using the intact and same-report histories only.

![Conditional gains with intact versus same-report context and group attributions](../demo/layer-restoration.png)

Middle-only access improves conditional loss over the same-report
swap by **0.03927 [0.02457, 0.07012]** nats/token on Canada and
**0.04496 [0.02259, 0.08047]** on the UK reports. With all groups
open, these gains are **0.07900 [0.03413, 0.14931]** and
**0.09348 [0.04762, 0.16761]**. Thus middle-only access captures
about half of the joint content-specific effect on each panel.

The joint conditional gain minus the sum of singleton gains is
**−0.07318 [−0.26640, 0.15934]** on Canada and
**+0.04899 [−0.10864, 0.24783]** on the UK reports. These data
leave the sign of that interaction unresolved on both panels.
Shapley attribution divides the joint effect by averaging each
group’s marginal gain over the six opening orders. The UK late
attribution is positive, and the three Canadian attributions
all have intervals spanning zero. The intervals resample eight
pairs of reports and cover eight prespecified effects per outcome
and collection. Pair-access bars are descriptive.

For the same unseen targets, the mean norm of the intact-minus-
swap final-state change is **24.13** for early-only access and
**10.97** for joint access in Canada. In the UK these are **24.29**
and **11.29**. Adding the three singleton state changes yields
mean cosine **0.262** and **0.247** to the joint state change.
A larger final-state movement can thus coexist with worse
prediction. The state-space comparison also shows how far the
joint change departs from the sum of isolated changes.

## How the access switch works

At a closed layer, the older and recent streams each run the
ordinary causal block on their own tokens. At an open layer,
the same block processes their concatenation. The recent suffix,
absolute positions, weights and native attention implementation
are fixed. Opening access never allows a recent token to influence
an earlier token. Lean verifies the corresponding abstract
two-stream invariance and the three-group Shapley identity.
[Lean proofs](CausalLayerAccess.lean) · [Compiler and axiom audit](CausalLayerAccess.audit)

For every batch, the all-open state matches the native full
context bitwise and the all-closed state matches the native
short context bitwise. The two mixed-mask fixtures also match
earlier states exactly after perturbing the suffix. The first
replay passed these within-run checks using batches of four.
A small discrepancy against the archived BF16 scores led us
to replay with the archive’s batch size of eight. That replay
matches the archived full and matched replacement score gains
to within (10^{-6}) nats/token. The layer masks and
decision rules stayed fixed. HPG arrays **55140055** and
**55143405** completed on RTX 6000 GPUs.

Both report collections were already opened. This experiment
localizes a native behavior for the particular block intervention.
It leaves learned memory writes and independent-source transfer
to a separate comparison. [Canadian aggregates](layer-restoration-canada.json) · [UK aggregates](layer-restoration-nao.json)
