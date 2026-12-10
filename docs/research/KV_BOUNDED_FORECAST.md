# Can a recurrent state carry useful context?

We gave the frozen 256-token decoder forecast a state built by
scanning the preceding 64 tokens. The same state serves the forecast
positions in each window. It can shift mass among the original top 32
candidate tokens, leaving all other probabilities intact. The frozen
token embeddings share a fixed 32-dimensional projection. Capture
recomputes the short forecast and requires exact archived shortlist
probability parity. A bounded recurrence lets us isolate whether
history becomes useful before changing the language model itself.
[Previous decoder-depth experiment](KV_DOWNSTREAM_DEPTH.md)

## Matched forecast states

Compare mean pooling, exponential decay, a GRU, and a signed-product
recurrent cell. The GRU and signed cell use the same parameter count,
starting weights, exposure, state width and readout for seeds 31, 47,
and 73. The two simpler summaries share the same trained readout.
Each checkpoint competes with initialization using teacher KL on
separate web calibration hosts. After sealing the selected checkpoint,
evaluate ordinary next-token log loss on held web hosts, New Zealand
reports, and USDA reports. Pair intervals resample hosts or reports
and average paired seeds within each unit.

A recurrent improvement requires paired 95% intervals above zero
against both the untouched short forecast and mean pooling on all
three sources, with positive gain in at least two seeds per source.
The signed cell must also pass against the matched GRU to support a
nonlinear architecture claim. Teacher KL tests whether distillation
succeeded. Fixed-support teacher and lexical-copy controls measure
what the output restriction leaves available.

## Training trajectory

All **12 of 12** validation selections chose age zero from ages
0, 1, 4, and 12. This includes all three seeds for both matched
7,267-parameter recurrent states and both smaller summary controls.
Age zero is the initial projected state mechanism with a small
random readout. The unchanged 256-token forecast remains the
reference. The selected checkpoints therefore provide a held
assessment of the validation rule, while the calibration curves
show the results of fitting on the training tapes.

## Held predictions and state geometry

The signed cell's gains over the 256-token reference are
indistinguishable from zero on all three sources. All gains below
are in millinats per token, with paired 95% intervals.

| Comparison | Web hosts | New Zealand reports | USDA reports |
| --- | ---: | ---: | ---: |
| Signed product vs 256 tokens | 0.0000 [−0.0011, 0.0011] | −0.0005 [−0.0028, 0.0016] | −0.0002 [−0.0019, 0.0016] |
| GRU vs 256 tokens | −0.0035 [−0.0067, −0.0003] | +0.0003 [−0.0058, 0.0061] | +0.0012 [−0.0040, 0.0059] |
| Signed product vs GRU | +0.0035 [0.0001, 0.0069] | −0.0008 [−0.0065, 0.0047] | −0.0014 [−0.0061, 0.0036] |

Neither recurrence clears the next-token or teacher-KL gate. The
small web difference between the cells comes from the selected
initial GRU losing ground. The signed mechanism leaves fixed-effect
memory choice almost unchanged, within 0.011 percentage points of
the short forecast on every source. Reset and shuffle comparisons
describe the selected initial states.

The signed representation has mean effective covariance dimensions
of **19.7, 15.2, and 13.1**, versus **12.2, 10.2, and 8.5** for the
GRU. Effective dimension here is the squared sum of covariance
eigenvalues divided by the sum of their squares. The signed cell
spreads variation across more directions at initialization.
This is a geometric difference without a corresponding improvement
in held predictions.

![Calibration curves, held loss intervals, and state covariance dimension for the four forecasts](../demo/kv-bounded-forecast.png)

The three held panels comprise 23,040 tokens across 171 web hosts
and 8,192 tokens across 16 reports in each independent publisher.
[Held metrics, interventions, and checkpoint traces](kv-bounded-state.json)

## The output restriction leaves room to improve

We also applied the 320-token teacher's conditional distribution
while keeping the short model's top-32 mass and all probabilities
outside that support fixed. It still improves observed next-token
loss by **18.67 [13.89, 23.95]**, **39.33 [30.79, 47.80]**, and
**31.41 [20.56, 43.11]** millinats per token on web, New Zealand,
and USDA. This preserves **59%, 62%, and 63%** of the unrestricted
teacher's point-estimate gain. The teacher processes the whole prefix
jointly, so this measures the gain accessible on the same output
support when given a stronger forecast. A literal projected-token
repeat control selects coefficient zero on calibration.
[Fixed-support teacher and copy diagnostic](kv-state-support.json)

## What the mathematics establishes

Lean verifies coordinate boundedness for both cells and the exact
product of retention factors when writes and gates are held fixed.
A counterexample shows that even with an interior gate and bounded
writes, state-dependent updates can expand small state differences
or sustain a two-cycle. The examples establish what the update form
allows under boundedness alone.
Exponential decay is already sensitive to order. Exchanging
two writes changes the state by their difference times the squared
write gate. Shuffling therefore tests a property shared by simple
decay, with stronger evidence needed to attribute it to learned
recurrence. [Lean proof](BoundedForecastState.lean) ·
[Axiom audit](BoundedForecastState.audit)

On the first matched training minibatches, the state-to-readout
gradient norm ratio ranges from **1.25–2.30%** across the two cells
and seeds at the actual initialization. A zero readout blocks the
state gradient exactly. Scaling the readout 16-fold raises the
ratio to **20.14–36.88%**, with a smaller change in the actual
first AdamW state update, from **0.114–0.124** to **0.148–0.151**
in parameter-vector norm. This probe measures one update on
training data and leaves the effect of initialization on learning
and transfer open. [Initial credit diagnostic](kv-state-initial-credit.json)

## Reproduction record

HiPerGator jobs 55173392 and 55173584 captured training input and
fitted the twelve arms. Job 55173744 sealed checkpoints before
55173745 captured held inputs and 55173746 evaluated. Jobs 55174045
and 55174130 produced the support and first-update diagnostics.
Lean 4.23.0 checks all seven statements with warnings treated as
errors. The audit lists only standard axioms.
