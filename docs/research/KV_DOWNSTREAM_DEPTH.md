# When does the downstream model settle a memory choice?

Follow the same two candidate memory states through the decoder. At
each sampled depth, apply the frozen final normalization and output
weights to both states. Weight their signed token-score differences
by the fixed 320-token causal forecast, on the same 32-token
shortlist. Use the fully wide, final fixed-support score as the sign
reference and the archived BF16 exact swap as the ordinary-loss
reference. The comparison keeps the original two memory records,
checkpoint, context, and token candidates fixed.
[Previous local transport comparison](KV_LOCAL_TRANSPORT.md)

Completion zero is the common layer's post-attention anchor.
Completion one applies the rest of that block, including the MLP.
Later completions add whole decoder blocks. Every early comparison
uses the same windows with at least four completions available.
A signed permutation preserves the displacement norm at the common
midpoint and supplies a direction control. All final wide outputs
match the archived counterpart.

## The first four completions

| 320-token forecast | Web hosts | New Zealand reports | USDA reports |
| --- | ---: | ---: | ---: |
| Sign agreement, local anchor | 50.28% | 50.91% | 50.05% |
| Sign agreement, after four completions | 57.26% | 55.12% | 53.57% |
| Four completions vs local anchor, percentage points | +6.98 [4.08, 10.23] | +4.21 [0.61, 8.94] | +3.52 [−0.26, 7.71] |
| Four completions vs signed permutation, percentage points | +7.34 [4.33, 10.67] | +4.78 [1.46, 9.01] | +3.97 [0.68, 7.62] |

Intervals resample whole hosts or reports and adjust for the two
geometry contrasts. Four completions beat the permutation on all
three panels. The comparison against the local anchor is unresolved
on USDA, so the joint geometry rule remains unmet. The routing
rule also misses. Versus pair attention, four completions gain
**−0.000006 [−0.000225, +0.000205]** nats/token on web,
**+0.000195 [−0.000195, +0.000675]** on New Zealand, and
**−0.000072 [−0.000416, +0.000289]** on USDA.

The early ordering is unstable even on cases initially correct
relative to the final choice. About **56–58%** of these cases
reverse at least once across the next three sampled checkpoints.
Lean verifies that a positive margin survives all later updates
when it exceeds the sum of their absolute changes. This gives a
sufficient stopping condition if that future drift can be bounded.
[Lean proof](DepthMargin.lean) · [Axiom audit](DepthMargin.audit)

A final correct choice can hide intermediate reversals. The Lean
file also verifies a two-update construction whose initial and
final margins are both +1 and whose intermediate margin is −1.
The actual model's margins depend on the forecast and the local
record pair. The proof gives an exact sufficient bound for any
specified finite sequence of margin updates.

## What is visible before the final block?

Four completions reach the final output on windows that start with
exactly four remaining. A post hoc sensitivity check drops those
windows (16 web, 4 New Zealand, and 3 USDA). Four completions now agree
with the final choice on **51.51%, 51.13%, and 50.09%**. The respective
gains over the local anchor are **+1.25 [0.35, 2.16]**,
**+0.19 [−0.93, 1.44]**, and **+0.04 [−0.96, 0.99]** percentage points.
Only the web contrasts against both local and sham survive this check.
[Strict sensitivity aggregates](kv-depth-strict.json)

A second probe aligns windows by the number of decoder blocks
remaining. It uses the original common stratum of windows with at
least four completions available.

| Sign agreement with final choice | Web hosts | New Zealand reports | USDA reports |
| --- | ---: | ---: | ---: |
| Four blocks remaining | 51.32% | 50.02% | 49.81% |
| Two blocks remaining | 51.62% | 51.51% | 49.35% |
| One block remaining | 52.93% | 52.44% | 51.04% |
| Final readout | 100% | 100% | 100% |

With one block remaining, the pooled token-effect correlation is
**0.647, 0.663, and 0.619**, even though the weighted choice is close
to a coin flip. Its ordinary next-token loss gain over pair
attention is unresolved on all three panels. A token-effect vector
can resemble the final vector while its projection onto the fixed
forecast points the wrong way. Final agreement is 100% by definition.
This probe uses the frozen output head throughout and leaves open
whether a learned readout could extract the choice earlier.
[Near-output aggregates](kv-depth-remaining.json)

![Early and late memory-choice agreement and ordinary-loss comparisons](../demo/kv-downstream-depth.png)

The early curve uses the original common stratum, including windows
completed at the fourth step. The bars show held uncertainty intervals
for ordinary-loss gains over pair attention.

## A local rank-four correction

An additive rank-four map fits the residual error of the original
local lens in its 32 relative token-rank slots. This is a training-
only reduced-rank regression. Other fits use independent-rounding
labels, a shuffled residual target, and fixed energy and random
bases with the same effective rank. The fixed bases have fewer
fitted degrees of freedom. All arms keep the same cached inputs,
unchanged model parameters and 320-token forecast.

The supervised correction improves over the original lens on USDA
by **0.000167 [0.000007, 0.000333] nats/token**, with an unresolved
difference against pair attention. On web and New Zealand the
ordinary gain over both references remains uncertain. The
correction reduces pooled effect correlation on both of those
panels, and the routing gate fails. This tests one small corrective
map applied to the local lens before a downstream suffix is run.
[Rank-four controls and loss](kv-depth-rank-four.json)

## Reproduction record

HiPerGator jobs 55171670 and 55171726 produced the early replay and
aggregate. Jobs 55172216 and 55172229 produced the near-output probe.
Job 55172852 produced the strict sensitivity check. Jobs 55172118 and
55172147 fitted and evaluated the rank-four controls. The early and
near-output full branches exactly reproduce the archived wide effects
and utilities, and the near-output probe also matches the forecast
weights exactly. The early common stratum contains 34,560 pairs in 130
web groups, 12,544 pairs in 16 New Zealand reports, and 11,008 pairs in
16 USDA reports.
[Early replay aggregates](kv-downstream-depth.json)
