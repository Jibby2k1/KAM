# Does learning a nonlinear ranking margin improve retrieval?

A fitted rank-16 score recovered most of a frozen decoder's
older-context benefit. It missed a strict two-millinats loss margin
on some held sources. We tested whether learning the teacher's
key-ranking margin could close that gap, and whether the added
nonlinearity helps compared with the same number of linear
parameters. [Earlier low-rank routing study](KV_ROUTING_RANK.md)

## Identical scores before training

Both arms start from the same rank-8 or rank-16 weighted basis
and learn separate query and key projections. In the linear
arm, each coordinate has a learned constant gain. In the
nonlinear arm, the corresponding gain depends on the value of
that coordinate through a bounded odd gate. Both gains start
at zero. The heads therefore have identical initial scores and
use the same number of parameters, capacity, samples, optimizer
updates, and three paired seeds.

Lean verifies that the nonlinear coordinate map has a nonzero
three-point curvature on a fixed input line when the gate
contributes. A constant gain cannot reproduce that curvature.
Query and key features still combine through one product per
coordinate, so the extra expressivity changes the embedding
geometry while preserving the dimension of the final score
factorization. A CPU fixture checks the matched initialization,
curvature, finite gradients, and numerical score-table rank.
[Lean proof](MarginFeatures.lean) · [Axiom audit](MarginFeatures.audit)

## Training improves fit before it improves transfer

Train on 48 hosts to match the teacher's distribution over
older keys and separate its exact top four from the strongest
outside competitor. Select one checkpoint age per architecture,
rank, and seed across all layers using teacher mass retained
on 32 disjoint calibration hosts. Selection considers steps
0, 32, 128, and 256. Age zero is the untrained weighted
basis. No observed next-token targets enter this fit.

At rank 16, the linear and nonlinear fits increase training
mass recovery from **95.55% to 96.82%** by the last checkpoint.
Calibration mass falls from **94.67% to 94.28–94.29%**.
All six rank-16 fits therefore choose step zero. Their held
comparison tests the calibration decision and compares equal
scores, while the trajectories show how the trained scores
change. At rank 8, all six fits choose step 32, when calibration
mass rises from 89.73% to 89.84%. Continuing training makes the
training curves improve while the calibration result recedes.
The nonlinear and linear training curves are nearly coincident
at both widths.

## Held prediction

Each cell below is the loss gain in millinats per token, with a
paired 95% interval. The dot products used by the rank-16
selections yield identical held loss on all four sources. These
selected heads preserve the weighted basis's gains and miss the
same strict margin versus full-rank selection.

| Rank-8 comparison | Held web | New Zealand | USDA | UK NAO |
| --- | ---: | ---: | ---: | ---: |
| Linear versus its initial basis | +0.85 [0.32, 1.50] | +1.65 [0.68, 2.64] | +1.17 [0.19, 2.09] | +1.02 [−0.28, 2.36] |
| Nonlinear versus its initial basis | +0.83 [0.30, 1.46] | +1.46 [0.59, 2.37] | +0.96 [0.04, 1.84] | +0.72 [−0.68, 2.05] |
| Nonlinear versus matched linear | −0.02 [−0.13, 0.07] | −0.18 [−0.37, 0.004] | −0.21 [−0.43, −0.02] | −0.30 [−0.70, 0.06] |

The positive rank-eight advances over the starting basis are
small relative to the remaining full-rank gap, about 3–7
millinats per token on the four panels. Their initial basis
comparison uses the earlier score implementation. Centering
keys before the dot product is ranking-equivalent in exact
arithmetic but can change a few boundary ties in float32. In
the untrained rank-16 control its observed loss difference
is at most 0.003 millinats per token. The primary paired
comparison uses the same implementation for both arms.
[Full held scores and learning traces](kv-learned-margin.json)

![Training and calibration mass over optimization and held paired loss differences at ranks eight and sixteen](../demo/kv-learned-margin.png)

## What moved in the learned reader?

Freeze the selected rank-eight projections and set only their
coordinate gains back to zero on calibration. This changes
the chosen set on **1.69%** of nonlinear query–head rows.
Updating the underlying projections with gains disabled changes
the chosen set on **23.22%** relative to initialization. The
nonlinear gain path adds 0.0095 RMS centered score units,
compared with 0.1485 for the total fitted score move. These are
magnitudes of separate interventions, so their squared values
need not add. With projections held fixed, including the
nonlinear gains changes retained teacher mass by −0.0034
percentage points on these calibration hosts.

The extra coordinate flexibility is present in the model,
yet the fitted routing changes come mostly through its linear
projections in this training regime. This helps explain why the
matched rank-eight learners track each other even when training
improves over the starting basis.
[Calibration gain-path removal](kv-learned-margin-gains.json)

## Which ranking errors change predictions?

On calibration only, keep the first old key and all other
decoder blocks fixed to the native four-key selection rule.
In blocks 7, 15, and 23, exchange either the fourth- or the
first-ranked content key for the fifth. The key count remains
constant. Reversing the same four selected indices reproduces
the reference output exactly.

Across 134 calibration hosts, the block-7 first-to-fifth edit
costs **6.49 [3.99, 9.22]** millinats per token. The cutoff edit
costs **0.08 [−0.08, 0.25]**. The corresponding separation is
smaller in block 15 and block 23. Within windows, the conditional
older attention margin has absolute token-level correlation
below **0.024** with loss for every edit. The ordering of group
averages can be informative when the margin gives little
guidance about individual predictions.
[Actual swap losses and margin stratification](kv-learned-margin-causal-swaps.json)

A second calibration probe differentiates the frozen suffix
at the native attention output and tests the prediction against
the **actual finite replacement**. For cutoff edits, the
gradient predicts the direction of the window loss change in
**90.6%, 93.8%, and 100%** of 32 windows in blocks 7, 15, and
23. For the larger edit at block 7 it predicts an average
**−0.65** millinats per token, while the actual cost is **+5.53**.
The gradient holds the baseline's discrete routing locally fixed.
This test supports using it to study near-cutoff decisions and
sets a scale limit on that interpretation.
[Actual versus first-order estimates](kv-learned-margin-suffix-credit.json)

## Reproduction record

HiPerGator job 55181003 captures training and calibration labels
from the frozen 320-token decoder. Job 55181382 fits twelve
selectors, and 55181443 seals the selected checkpoints.
Jobs 55181444 and 55181829 produce the four-source held
comparison. The full-rank control matches prior held loss
exactly. Jobs 55181479 and 55182422 check the score fixture
and calibration gain intervention. Jobs 55182521 and 55182522
run and summarize the causal swaps. The first attempt, 55181909,
stopped on a module path before scoring. Job 55182933 measures
the first-order comparison. Job 55181933 renders the
figure. Lean 4.23.0 checks all five statements with warnings
treated as errors and only standard axioms.

[Standalone score and curvature fixture](../../scripts/replay_inputs/kv_learned_margin/fixture_margin.py)
