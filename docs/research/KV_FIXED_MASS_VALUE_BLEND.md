# Change one value while keeping its attention mass fixed

The earlier cutoff experiment found large hindsight gains from
key swaps, while a learned selector supplied little ordinary
held gain. Here we keep key selection fixed at the edited
block and instead correct its value read. This tests whether
the earlier failure comes from making a discrete key choice.
[Cutoff credit experiment](KV_CUTOFF_CREDIT.md)

## A bounded continuous correction

At decoder blocks 15 and 23, keep the protected first key
and native four content keys. At each current query, keep
the fourth key's original attention mass and blend its value
toward the mean value of candidates ranked five through
eight. The other slots retain their scores and values.
The cost of computing the alternative mean and a dense
reference remains outside the four-key mask. This diagnostic
uses full contextual values and does not measure an efficient
implementation.

The query-dependent coefficient minimizes squared head-output
error to the dense local read. If (d) denotes the value
change at full dose and (r) the difference to the dense
output, the coefficient is the projection of (r) onto (d),
clipped to the interval from zero to one. Lean checks the
quadratic minimizer and shows that its local error cannot
exceed the no-edit error under the stated real-arithmetic
conditions. Compare fixed half blends, exact native output,
and a sham rotating the adaptive coefficient across heads
at the same query. The sham keeps the coefficient list
while changing which value direction receives each coefficient.
[Lean proof](BoundedValueBlend.lean) · [Audit](BoundedValueBlend.audit)

## Local geometry improves on all four held sources

The adaptive blend reduces immediate squared reconstruction
error by **7.0–8.4%** at block 15 and **5.0–6.1%** at block 23.
The corresponding head-rotated controls remove roughly **2–3%**
and **1–1.5%**, respectively. All protected native reference
scores and zero-dose outputs match exactly.

| Held source | Gain over native four | Gain over head-rotated sham |
| --- | ---: | ---: |
| Web | +0.038 [−0.014, 0.090] | −0.003 [−0.044, 0.038] |
| New Zealand | +0.075 [−0.017, 0.169] | +0.079 [0.006, 0.156] |
| USDA | +0.043 [−0.073, 0.156] | +0.035 [−0.039, 0.105] |
| UK NAO | −0.085 [−0.168, −0.007] | +0.002 [−0.112, 0.102] |

The held table reports millinats per token and paired 95%
intervals. The adaptive blend misses the ordinary-loss gate.
On New Zealand it improves over the rotated sham, with an
unresolved difference against the native model. On UK reports
the native model leads. The continuous correction succeeds
at its immediate reconstruction objective while ordinary
prediction remains unchanged within uncertainty on three
sources and worsens on one.
[Calibration and held geometry and loss](kv-fixed-mass-value-blend.json)

![Adaptive value reconstruction and paired held next-token gains](../demo/kv-fixed-mass-value-blend.png)

HiPerGator job 55186190 runs the calibration pilot. Array
55186423 replays the frozen controls on the four held panels;
55186867 renders the figure. Lean checks all three statements
with warnings treated as errors and only standard axioms.
