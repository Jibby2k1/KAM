# How much specialization survives retraining?

A routing strategy can look excellent when we let it inspect each model's mistakes. Make it choose the same expert for the same passage across 16 starts, and most of that opportunity disappears.

![Three ways of choosing between two experts](routing.png)

Each point compares a spline query to dot attention, a radial score, or its own trained query with bends removed. Fixed and movable refer to knot locations. Blue chooses whichever expert had lower loss for each window in each start. Green makes a single choice for that window based on average loss across starts. Orange applies the choice from 15 starts to the remaining one, cycling through all 16. All three use the true labels from the same passage. They are diagnostics, including the orange crosses.

## A worked example

Take fixed knots against radial on Kubernetes. An expert choice tailored to each fit saves 12.18 millinats per target. A common oracle saves only 2.95. Carrying the other fits' decisions across costs 0.21. Against dot the corresponding savings are 2.64, 0.50 and −0.17. No common oracle reached 5 on either panel. These particular frozen models offer little support for routing by passage. Token-level routing, access to a model's state and joint expert training could give different results.

## Why the distinction matters

Let Δ be the loss of the first expert minus the second. The best possible saving over the better constant expert is

    (mean |Δ| − |mean Δ|) / 2.

This follows by writing the minimum as half the sum minus half the absolute difference. Consistent one-sided dominance gives exactly zero. For one decision per passage, average Δ across starts before taking its absolute value. Opposite signs cancel. Choosing separately can only increase oracle savings. [Lean identities](Expert.lean) · [Axiom audit](Expert.log)

These descriptive results use previously examined 150-target windows. Each panel has its own hindsight constant baseline. All 32 saved result files passed hash checks. We checked the expression against direct minima and recomputed held-start decisions with explicit deletions. [Scores in nats](screen.csv)

[When a bend helps on new examples](BEND.md) derives a separate squared-error criterion for a frozen update.
