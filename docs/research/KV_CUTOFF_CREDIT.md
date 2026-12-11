# Can the model learn which cutoff swaps help prediction?

The previous rank-margin fits improved agreement with the
teacher on training hosts. A frozen-suffix gradient predicted
the direction of small calibration edits at blocks 15 and 23.
We test whether that credit can guide the fourth-key choice.
[Matched rank-margin study](KV_LEARNED_MARGIN.md)

## Fix the top three and preserve the original fourth as a bypass

The first older key and three top-ranked older content keys stay
available. The only learned decision is whether to keep the
fourth key or choose from ranks five through eight. The frozen
decoder supplies exact old keys and values. The local change
from exchanging one key is known exactly and is paired with the
gradient of the observed next-token loss at that attention
output. This produces signed training labels. Its local
first-order interpretation depends on the baseline computation.

We compare the signed-credit fit with matched native-score and
shuffled-credit fits. They share compressed query–key features,
parameter counts, windows, and three paired subsample seeds.
Fit sizes are 12, 24, or 36 hosts selected from 48 training
hosts. The primary held comparison uses rank 16 and 36 hosts.
On 32 disjoint calibration hosts, choose a single threshold
per fit using actual next-token loss. The exact native decision
is an eligible bypass. Other layers and earlier recent queries
keep the original policy.

## An outcome-aware oracle verifies that useful swaps exist

Apply the minimum-gradient-cost replacement rank using the actual
observed token. The oracle gains **8.01 [6.52, 9.59]** millinats
per token at block 15 and **2.03 [1.72, 2.35]** at block 23.
Applying both gains **9.98 [8.26, 11.81]**, versus
**0.02 [−0.12, 0.17]** for the cross-host sham. The sham keeps
the histogram of replacement ranks and the same count of edits.
The calibration oracle shows that the signed derivative picks
useful finite replacements when it can see the outcome.
[Privileged oracle and edit-matched sham](kv-cutoff-credit-oracle.json)

Lean verifies the exact normalized attention displacement, an
oracle dominance inequality, and a finite information limit.
If two contexts share the same observable features and have
opposite swap gains, an observation-blind randomized choice
has zero mean gain on the pair. A choice that knows the outcome
can still profitably edit one context. The example illustrates
an information gap. The experiments do not establish that this
particular collision occurs in the decoder.
[Cutoff proof](CutoffCredit.lean) · [Axiom audit](CutoffCredit.audit)

## Finite calibration favors the bypass

At either width, two of three signed-credit fits choose exact
no-edit. The remaining fit gains **0.008 millinats per token**
at rank 8 and **0.0015** at rank 16 on the same examples used
for selecting the threshold. On the calibration proxy, the
unrestricted rank-16 credit score loses useful signed gain at
block 15 as training grows from 12 to 36 hosts. This limited
learning curve does not imply that more training data would
fail in general. It shows the label can be useful to an oracle
without transferring through this small separable score.

At zero threshold, the three rank-16 learned policies edit
78–80% of rows, close to the oracle's 73%. Their finite
calibration losses rise by **0.20–0.26** millinats per token.
The signed proxy is more useful when selected using the actual
outcome than when predicted by this score. Calibrating a
conservative threshold removes most of the learned edits.

## Held ordinary prediction

The primary rank-16 signed-credit fit gives the following
paired gains in millinats per token. In two of three seeds its
selected policy is exact bypass. The remaining seed edits about
3.4–4.1% of eligible head–query rows.

| Held source | Gain over native rank four | Gain over matched score fit | Gain over shuffled labels |
| --- | ---: | ---: | ---: |
| Web | +0.004 [−0.001, 0.010] | +0.004 [−0.002, 0.009] | +0.004 [−0.001, 0.010] |
| New Zealand | +0.007 [−0.005, 0.019] | +0.008 [−0.003, 0.020] | +0.007 [−0.005, 0.019] |
| USDA | +0.004 [−0.009, 0.019] | +0.002 [−0.016, 0.019] | +0.004 [−0.010, 0.019] |
| UK NAO | +0.003 [−0.015, 0.030] | +0.004 [−0.014, 0.030] | +0.004 [−0.014, 0.031] |

The learned cutoff policy misses the primary gate. Every native
reference matches the prior held replay exactly. With rank eight,
all observed-credit comparisons against native are also unresolved.
[Training-size curves, finite calibration, and held counts](kv-cutoff-credit-held.json)

![Privileged cutoff gain, exact finite calibration, and held cutoff comparisons](../demo/kv-cutoff-credit.png)

## Target-free credit from a dense teacher

Replace the observed token in the gradient with the full-access
model's detached probability distribution. If the detached target
is the four-key model's own distribution, the expected logit
gradient is zero. Lean verifies that the difference of the two
distributions is the gradient of the expected logit score. The
measured self-gradient RMS is about 10⁻⁹ at block 15 and
2.7×10⁻¹⁰ at block 23, versus 1.7×10⁻⁴ and 3.7×10⁻⁵ using
the full-access target.

On 32 calibration hosts, jointly applying the dense teacher's
cutoff choices improves full-teacher KL by **0.44 [0.33, 0.57]**
millinats per token. Observed next-token gain is
**0.30 [−0.01, 0.62]** over native four and
**0.37 [0.02, 0.74]** over the replacement-rank-matched sham.
This is much smaller than the outcome-aware oracle's gain.
[Teacher expectation proof](ExpectedScore.lean) ·
[Axiom audit](ExpectedScore.audit) · [Target-free calibration](kv-cutoff-teacher-credit.json)

## Target-free transfer on held sources

Freeze the dense target-free rule and evaluate both blocks
together on four held source panels. The comparison uses 23,040
web target positions and 8,192 on each publisher. All contrasts
below are in millinats per token with paired 95% intervals.

| Source | Observed gain over native four | Observed gain over sham | Full-teacher KL reduction |
| --- | ---: | ---: | ---: |
| Web | +0.35 [0.19, 0.51] | +0.31 [0.15, 0.47] | +0.41 [0.37, 0.45] |
| New Zealand | +0.28 [−0.06, 0.63] | +0.21 [−0.12, 0.52] | +0.56 [0.49, 0.62] |
| USDA | +0.56 [0.16, 0.96] | +0.60 [0.21, 1.01] | +0.60 [0.48, 0.73] |
| UK NAO | +0.17 [−0.21, 0.56] | +0.22 [−0.08, 0.52] | +0.61 [0.53, 0.70] |

The rule improves teacher agreement on all four sources and
ordinary prediction on web and USDA. The prespecified four-source
ordinary-loss gate remains unmet. The rule needs an additional
dense teacher forward pass and gradient. Its value is evidence
about the target information that enables a cutoff correction.
[Held teacher-expectation results](kv-cutoff-teacher-transfer.json)

The expected first-order score gain is bounded by the sum of
the absolute probability differences between the baseline and
target, multiplied by the largest edited logit magnitude. This
Lean bound gives another reason that a teacher close to the
baseline supplies a smaller local gradient. It does not bound
the full nonlinear rollout at a finite edit.

## Reproduction record

HiPerGator jobs 55183386 and 55183421 capture and verify the
signed data. Job 55183851 runs the outcome-aware oracle. Jobs
55183903 and 55184295 fit and calibrate the matched models, and
55184454 seals those decisions. Jobs 55184455 and 55184539
run and summarize the four held panels. Job 55184903 runs
the dense target-free calibration. Array 55185643 runs the held
teacher replication. Jobs 55185010 and 55185708
render and verify the comparison. Job 55185736 checks the public
cutoff fixture. Lean 4.23.0 checks the nine statements with
warnings treated as errors and only standard axioms.

[Visible cutoff features and conservative-decision fixture](../../scripts/replay_inputs/kv_cutoff_credit/fixture_credit.py)

[Fixed-mass continuous value correction](KV_FIXED_MASS_VALUE_BLEND.md)
