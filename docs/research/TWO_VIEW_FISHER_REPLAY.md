# Two-view Fisher changes prediction movement more reliably than accuracy

We replayed one update from each of three archived KAM checkpoints. The fitting update used four batches per seed. Evaluation used the same 3,822 targets from 32 separate development hosts in every seed. All scores refer to already-opened data and one-step changes at a common fitted memory-on KL.

The three Fisher directions used the same active loss gradient in a nine-dimensional subspace. It contains pooled and single-batch decoder Adam directions and four membership-head axes. The active-only metric uses a small identity ridge. The two-view metric adds memory-off Fisher with the same trace as active Fisher. A control adds the same trace in the identity direction. The pooled decoder Adam proposal, with archived momentum, is a replay reference. Steps were resized to the same measured active KL within each seed. The target fitting budgets were 0.0300, 0.0283 and 0.0853 millinats per token. Recomputing the Fisher at half the finite-difference size changed the matrices by at most 0.123% in relative Frobenius norm.

| Two-view Fisher minus active-only Fisher | Seed 1101 | Seed 1102 | Seed 1103 |
|---|---:|---:|---:|
| Active log-loss gain | +0.189 | +0.203 | +0.358 |
| Memory-off log-loss gain | −0.007 | −0.050 | −0.098 |
| Memory-off KL | −0.007 | −0.008 | −0.026 |

All entries are millinats per target. Positive log-loss gain means better predictions. Negative KL difference means a smaller movement in predicted probabilities.

The memory-off distribution moved 29–39% less than with active-only Fisher and 36–56% less than with isotropic damping. The active predictions improved over active-only Fisher in all three seeds and over isotropic damping in two. The two-view update missed the requirement to improve memory-off loss over both controls in every seed. In two seeds the weakest fitted active direction also had small memory-off curvature on the evaluation hosts. The equal-mixture example establishes a possible blind direction, and this replay measures a particular set of directions reachable from trained checkpoints.

The observed reduction in movement makes the two-view metric a tool for controlling drift in this subspace. Its effect on the labeled losses gives no basis to advance a longer optimizer run from this diagnostic. The study covers three checkpoints, one step each and a reused web panel.

![The two-view optimizer reduces memory-off KL in every comparison. Memory-off log-loss gain is smaller than active-only Fisher in all three seeds.](../demo/dual-view-replay.png)

[Per-seed budgets, controls and strata](TWO_VIEW_FISHER_RESULTS.json) · [Worked mixture example and Lean proof](LEARNING_GEOMETRY_FIXTURES.md)
