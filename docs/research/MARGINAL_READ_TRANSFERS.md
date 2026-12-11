# Can one memory read be spent better elsewhere?

Starting from two older keys per target, give some targets a third
key and ask the same number of other targets to give up their
second key. This keeps the total read count fixed. A score-only
rule learns almost none of the gain available to an allocator
that sees the observed token.

| Reader | Learned gain | Hashed allocation | Hindsight gain |
| --- | ---: | ---: | ---: |
| Linear | +0.010 [−0.100, +0.103] | −0.056 [−0.156, +0.061] | +6.936 [+4.171, +8.967] |
| Signed | +0.037 [−0.079, +0.143] | −0.047 [−0.144, +0.045] | +6.950 [+4.192, +9.034] |

Gains are in millinats per token against fixed two; intervals
pair the three seeds and 64 development groups. The ridge
models learn to predict the benefit of adding the third key
and the gain or cost of removing the second, using normalized entropy
and a score gap. They fit on 64 other hosts. The six fitted
checkpoints have the same 37,072 calibration target positions.
Each allocates exactly 7,414 additions and 7,414 removals.
The learned comparisons do not pass the calibration gate, and
this score-only rule was not evaluated on external text.
[Calibration aggregate](marginal-read-transfers.json)

![The third key helps less on average. A learned allocation gives little gain, while hindsight moves many reads to more useful positions.](../demo/marginal-read-transfers.png)

## An exact allocation without a diminishing-returns assumption

Let aᵢ denote the gain of adding a read at token i, and rᵢ the
gain of removing one. If position i receives and j donates,
swapping their assignments changes the gain by
(aⱼ − rⱼ) − (aᵢ − rᵢ). Therefore a gain-maximizing allocation
can put all recipients ahead of donors in the order given by
aᵢ − rᵢ. Ties can be ordered without changing the objective.
For each cut in that order, take the best additions on the
left and best removals on the right, and choose the best cut.
Maintaining the best sums in prefix and suffix heaps gives
an exact allocation in O(n log n), including the sort. The
finite exchange property and absence of an inversion in an
optimal allocation were checked in Lean. The implementation
was compared with exhaustive allocation on 870 small inputs.
[Exchange proof](ReadTransferExchange.lean) · [Axiom audit](ReadTransferExchange.audit)

A second older key helps more than a third on average in both
reader families. On individual targets, however, the third
key has a larger realized gain than the second in **48.5–48.6%**
of the probe. Even with strictly descending attention weights,
a candidate can pull the read away from the useful direction
and the next candidate can pull it back. In a scalar example
the read goes from 0 to −1 to 2/7 as two successively lower
weight values are added. Any increasing utility first worsens
and then improves on those reads. [Verified scalar example and read identities](MarginalValue.lean)

The change in a normalized head read depends on the added
and removed values as well as their probability weights. If
w is the new key's unnormalized weight, v is its value, Z
is the previous total, and u is the previous read, addition
changes the read by w(v − u)/(Z + w). A large probability can
carry little immediate change when the candidate value is
close to what the head already reads. A separate finite
identity bounds the error of a teacher's expected log-score
credit by the L1 mismatch between teacher and outcome laws
times the largest absolute centered log-probability ratio.
[Read identity](MarginalValue.lean) · [Teacher credit identity](TeacherMargin.lean)

HPG job 55192272 verifies independently mixed budgets against
the corresponding full passes. Calibration jobs 55192273 and
analysis 55192499 completed. The read count is the intervention
budget. The study does not measure runtime savings.

[Earlier zero-or-four allocation study](ADAPTIVE_OLDER_READS.md)

## Value features and full-context teacher

The value-aware receiver observes the size and residual alignment
of the candidate head write in addition to the entropy and score
gap. On the same 64 disjoint calibration hosts it gains **0.064**
and **0.076 millinats per token** for linear and signed readers,
respectively. Training the same estimator to match the full-context
teacher's expected gain gives **0.099** and **0.144**. All
simultaneous intervals cross zero, including those against the
feature-permutation and score-only controls. The analytic read
displacement checks match the actual GPU head read after using
the exact selected indices at each budget. The preliminary
top-five ranking could order tied scores differently from the
attention implementation. All **2,826,000** audited head positions
have nested actual supports in this study.

The direct full-context teacher does better under its own outcome
distribution, by **0.931** and **0.942 millinats per token**.
The same selected actions give observed gains of **−0.031** and
**−0.001** against fixed two, with intervals crossing zero.
This direct replay bypasses fitting the feature model. In a separate
general identity, the current forecast's expectation of a revised
forecast's log-score change is the negative KL between them, so
using the current forecast itself as a teacher cannot certify
positive risk improvement. A distinct teacher can give positive
credit under its own law and still miss the observed outcome
contrast. [Value calibration](marginal-value-calibration.json) ·
[Direct teacher replay](marginal-teacher-allocation.json) ·
[Self-teacher Lean proof](SelfTeacher.lean)
