# What changed in the next-token prediction?

At a fixed prefix, divide the vocabulary into eligible IDs absent from the prefix and familiar IDs already present. A prediction can improve by assigning more probability to the correct group, by picking a better token within that group, or both. These effects separate exactly in log score.

## A worked example

Suppose A and B are eligible and C is familiar. The original model gives probabilities (0.20, 0.10, 0.70). The new model gives (0.30, 0.15, 0.55). If A occurs, the gain is log(1.5), about 0.405 nats. The entire gain comes from increasing eligible mass from 0.30 to 0.45. The conditional probability of A among eligible IDs stays at two thirds. If C occurs instead, the gain is log(0.55/0.70), about −0.241 nats.

## The two parts

Let S be the eligible set and m the sum of a model’s probabilities p over S. For an eligible target y, write r(y) = p(y)/m. For a familiar target use f(y) = p(y)/(1−m).

    Eligible target      log p(y) = log m       + log r(y)
    Familiar target      log p(y) = log(1 − m) + log f(y)

Apply the appropriate identity to both models and subtract. The difference of log group masses and the difference of conditional log probabilities add to the observed log-score gain. With positive probabilities, the observed target guarantees its group has positive mass. No conditional law on an empty group is needed.

For a teacher w normalized over the eligible IDs and an eligible target y, the training log score becomes

    (7/8) log p(y) + (1/8) Σᵢ wᵢ log p(i)
      = log m + (7/8) log r(y) + (1/8) Σᵢ wᵢ log r(i).

Both sums run over S. The coefficient on log m is one because all target weight stays inside S. The hard and soft objectives have the same explicit group-mass term at fixed predictions. Their different conditional terms may change the group mass during training through shared parameters. This equation concerns averaging log scores during supervision. Mixing probabilities at inference has a different formula.

## What centering removes

For fixed weights a on S summing to one, subtract the weighted average eligible log probability from each eligible log probability. Uniform weights give ordinary mean centering.

    z(i) = log p(i) − Σⱼ aⱼ log p(j)

Multiplying every eligible probability by the same positive constant adds the same offset to both terms. This leaves z unchanged. Conversely, if two models have the same centered vector on S, their eligible probabilities differ by one common positive factor. This follows by subtracting the two means and exponentiating the resulting constant log ratio. Thus centering discards the group scale while retaining all within-group odds. The comparison requires the same eligible set and centering weights for both predictions.

## Verification and limits

[Split.lean](Split.lean) proves eleven results for positive probabilities on finite sets, including normalization, score changes, complement mass, soft supervision and both directions of the centering statement. The weighted algebra uses only the unit-sum condition. For a probability interpretation use nonnegative weights. The proof does not determine which term changed in an actual model, guarantee training behavior, or certify estimation uncertainty.

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [audit](audit.log) verifies each declaration in order with warnings treated as errors and only the standard axioms propext, Classical.choice and Quot.sound.
