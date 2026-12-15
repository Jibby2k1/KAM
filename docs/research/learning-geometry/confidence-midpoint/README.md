# When does blending two forecasts beat them both?

[Explore the two-token example](https://www.raulv.dev/KAM/results.html#confidence-midpoint)

Suppose two readers of the same scores give different positive probability vectors p and q on the same finite token group. Average the two sets of logits, then normalize. Constant score offsets cancel, so the resulting probability for token i is

    mᵢ = √(pᵢ qᵢ) / Z,     Z = Σⱼ √(pⱼ qⱼ).

The geometric mean is at most the arithmetic mean. Summing gives Z ≤ 1. For **every** observed token i, the log loss saved against the average of the two losses is

    [−log pᵢ − log qᵢ]/2 + log mᵢ = −log Z.

The right side is the Bhattacharyya distance. It depends on the forecasts alone. This remains true if the two readers have separate scales for new and repeated tokens and we condition on one group. Identical group probabilities contribute the same loss throughout.

## Why matching or beating the average is insufficient

Write A and B for the two average losses over the dataset, M for the blend's average loss and D for the average distance across the evaluated groups. The better single reader has loss (A+B)/2 − |A−B|/2. Therefore

    improvement over the better reader = D − |A−B|/2.

The blend beats both exactly when 2D exceeds the absolute loss gap. This compares against the best fixed reader on the dataset. Choosing a different winner for each individual token is a stronger oracle.

For two scores (0,1), take multipliers 0.5 and 1.5. At a 73% frequency for the second outcome, the endpoint losses are 0.60908 and 0.60641 nats. The midpoint gets 0.58326. At 95%, its loss of 0.36326 trails the stronger endpoint by 0.08685. The improvement against the average is exactly 0.02448 in both cases.

## How the optimizer enters

With the same examples, features, curvature matrix and regularizer, a single Newton step is linear in its target gradient. If H is invertible and fixed, solving Hδ = −g for an average gradient returns the average of the two solutions. A linear readout then averages their unbounded score multipliers. This observation requires the same H. Separately refitting to convergence can change the relationship.

## Where the result can fail

Bounding the multiplier after averaging can give a different prediction from averaging bounded multipliers. For example, with limits [0.25,2], proposals −0.5 and 1.5 average to 0.5. Their bounded endpoints average to 0.875. For an observed token with score x, replacing multiplier b by b′ changes its loss by log(Z′/Z) − (b′−b)x, where the Z terms here are softmax normalizers. In this example, savings against average endpoint loss are +0.28960 for the first outcome but −0.08540 for the second. When clipping is active, check realized losses directly.

[Lean proofs](Midpoint.lean) · [Axiom audit](Midpoint.log) · [Independent numerical check](verify.py) · [Results](verify.log)

Lean verifies the exponential identity, affinity bound, per-token loss identity, strict comparison given the average identity, and normalizer correction. The link to Newton optimization is explained algebraically and checked separately on constructed data. The examples are synthetic. No transfer claim follows.
