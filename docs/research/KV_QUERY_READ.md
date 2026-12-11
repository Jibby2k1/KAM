# Reading old context with the current query

A 320-token teacher improved next-token predictions on a frozen
32-token shortlist, even when the short model's probability mass
outside the shortlist stayed fixed. A small recurrent history state
failed to recover that gain. We tested whether the readout needed
to change with the current query. [Bounded-state experiment](KV_BOUNDED_FORECAST.md)

## Matched comparisons

Every arm uses the same frozen 256-token forecast and candidate
embeddings. A 32-coordinate GRU scans the 64 preceding tokens. The
reader uses the GRU state, a projection of the frozen short-context
hidden state, and the preceding token embedding. An additive reader
and a product reader share their trainable matrices, initialization,
and examples. The product reader multiplies the projected history
by a gate computed from the current query. An independently fitted
query-only control sees only the short input.

For each reader and three seeds, compare distilling the 320-token
teacher with minimizing observed next-token loss directly. Select
age 0, 1, 4, or 12 on disjoint calibration hosts using the training
objective. Freeze all selections before capturing held query
features. Hold the short query fixed when removing or exchanging
history. Same-group exchanges provide a sham where a second window
is available. Report results on 171 web hosts, 16 New Zealand
reports, and 16 USDA reports.

The primary claim requires the direct-loss product reader to beat
the unchanged 256-token forecast and both matched direct-loss
controls on every source, with paired 95% intervals above zero and
positive gains in at least two seeds per source.

## Fitting and calibration

All nine direct-loss fits selected initialization. In the product
arm at seed 31, training next-token loss fell by 22.23 millinats
per token from initialization to age 12 while calibration loss
rose by 12.31. All nine teacher-distilled fits selected age 4.
The query-only control has the best average calibration teacher KL
among those selected fits, at 29.09 millinats, versus 29.25 for
product and 29.26 for additive.

## The interaction is real in the scoring function

Hold two candidates and the short forecast fixed. Calculate the
change in their log odds when exchanging histories, then repeat
with a different query. The difference of those two changes is
zero for a sum of separate history and query scores. For the
product reader it is the candidate-weighted product of the
history contrast and the query-gate contrast. Softmax normalization
cancels in log odds. Lean checks all four identities, and a
controlled four-case fixture verifies that the implemented product
reader can change the preferred candidate when the history and
query jointly determine the answer. [Lean proof](QueryReadInteraction.lean) ·
[Axiom audit](QueryReadInteraction.audit)

## What transferred to new text?

Positive values are gains over the frozen 256-token forecast.
Units are millinats per token with paired 95% intervals.

| Selected reader | Held web | New Zealand | USDA |
| --- | ---: | ---: | ---: |
| Direct-loss product | −6.09 [−6.83, −5.36] | −5.24 [−6.34, −4.10] | −4.16 [−5.16, −3.18] |
| Distilled additive | −1.39 [−1.87, −0.91] | +0.05 [−0.55, 0.70] | −0.85 [−1.41, −0.29] |
| Distilled product | −1.36 [−1.84, −0.89] | +0.01 [−0.55, 0.62] | −0.92 [−1.48, −0.36] |
| Distilled query only | −1.21 [−1.65, −0.77] | −0.10 [−0.68, 0.51] | −0.69 [−1.32, −0.14] |

The direct-loss fits select a random initial correction. Their
negative held gains measure that selection outcome. The trained
checkpoints' worsening calibration supplies separate evidence
about direct optimization. Distillation beats the selected direct
product arm on all three held sources. It falls short of the
untouched forecast on web and USDA and has an unresolved
difference in New Zealand. The product reader misses the
prespecified gate. Distilled product versus query-only estimates
are unresolved on each source. Replacing true history with a
same-report history improves the distilled product on USDA by
0.35 [0.13, 0.59] millinats per token. The web same-group sham
covers 17 of 180 windows; both publisher panels have a same-report
exchange for all 64 windows.
[Held metrics and training traces](kv-query-read.json)

![Training dynamics, held loss, and magnitude of the causal log-odds contrasts](../demo/kv-query-read.png)

## The geometry of the learned correction

A crossed exchange holds the short candidate set fixed and varies
old history and current query independently. In float64, every
measured mixed contrast matches the Lean formula to within
(10^{-10}). For the distilled product, the mixed contrast has RMS
0.00432, 0.00396, and 0.00394 log-odds units. Full history exchange
changes log odds by about 0.049 RMS on each source, and the teacher's
correction has RMS 0.54, 0.65, and 0.74. The cosine of the history
exchange direction with the teacher correction is +0.003, +0.012,
and −0.003. The product's greater capacity produces a measurable
interaction, with almost no alignment to the target in this probe.
[Crossed geometry](kv-query-read-geometry.json)

## Can privileged supervision find a better fixed state?

Fit a 32-coordinate read direction to the teacher's log-odds
correction on the first 64 positions of each held window, without
using the true next tokens. Score the later 64 positions. With
the trained product gate, the fixed direction gains
**−0.46 [−1.53, +0.61]**, **−2.40 [−4.13, −0.86]**, and
**−2.90 [−5.29, −0.50]** millinats per token on the three sources.
The ungated direction performs similarly. The teacher still gains
**+13.15**, **+35.95**, and **+31.86** on those same positions with
the same output support and mass. This fit tests one fixed state,
a particular ridge target, and the already trained query gate.
It motivates testing representations that keep separate older
records or change the state over prediction positions.
[Chronological read diagnostic](kv-query-read-oracle.json)

## Eight independently addressed blocks

The next comparison split the old prefix into eight records. Each
record stores an eight-coordinate mean of eight tokens. It compares
query-dependent dot weights, uniform weights on the same records,
an interleaved layout, and a separately trained short-only reader.
Validation chooses the checkpoint and forecast-correction scale,
including an exact zero-correction bypass.

| Addressed reader gain | Held web | New Zealand | USDA |
| --- | ---: | ---: | ---: |
| Versus bypass | −0.162 [−0.316, −0.009] | −0.205 [−0.430, +0.017] | −0.021 [−0.193, +0.159] |
| Versus uniform pooling | −0.005 [−0.014, +0.004] | −0.004 [−0.017, +0.010] | +0.004 [−0.012, +0.021] |
| Versus short only | −0.023 [−0.089, +0.044] | −0.126 [−0.266, +0.014] | +0.060 [−0.027, +0.142] |

Units are millinats per token. The addressed reader misses the
registered gate. Interleaved versus consecutive records and matched
history replacement also give unresolved differences. These are
eight frozen-embedding records with a shallow read. The result
leaves open which contextual computations the teacher uses.

Jobs 55176321 and 55176705 trained, sealed, and scored the slot
comparison. The first scoring attempt stopped before sealing on a
NumPy trace scalar in the weights-only checkpoint loader. The retry
allowlisted the trace scalar type and reused the original trained
files. [Slot results and calibration scales](kv-query-read-slots.json)

## Reproduction record

HiPerGator jobs 55174897 and 55175252 captured training inputs and
fitted the eighteen arms. Seal 55175542 preceded held capture
55175543 and evaluation 55175611. Jobs 55175745 and 55175950 produced
the crossed geometry and chronological read diagnostics. Job
55176322 rendered the figure after correcting the plotting
arguments in job 55175966. The fixed-support fixture ran under
55174745. Lean 4.23.0 checked all four statements with warnings
treated as errors and only standard axioms.

[Scoring head and CPU fixture](../../scripts/replay_inputs/kv_query_read/fixture.py)
