# A correction with a known blind spot

Suppose the model puts probability 0.20 on the token “to” and 0.10 on “tea”, with no other tokens beginning with t. The whole group gets 0.30. Move its probability to 0.36 by multiplying each member by 1.2. The new probabilities are 0.24 and 0.12. Odds within the group remain two to one. Every member improves by the same 0.1823 nats if it is the answer. Probability for other groups must fall to compensate.

For a target token, let p be the ordinary probability and P the total of its first-byte group. Define m as a mixture of the original group law and a fit-only histogram. Assign p times m/P to this token. Because the positive softmax has full support and the mixing weights are below one, division is well defined. The results sum to one. This step minimizes the combined distributional cross-entropy at fixed context under the specified weights. It preserves every within-group ranking.

Let q and Q be the refitted token and group probabilities. Its gain over the frozen correction is exactly

    log(q / (p m/P)) = log(Q/m) + log((q/Q) / (p/P)).

This separates a better group forecast from a better choice inside the group. The second term is identical for all of our positive group-only corrections. A refit that lowers the conditional probability of this target can win on it only if Q exceeds m. The [five verified statements](Redistribution.lean) check mass, order, loss change, the identity and this threshold, using standard axioms only. They apply pointwise. A mean gain does not imply the threshold is met on every observation.

Neither sign identifies the neural circuit. A negative within-group term can coexist with a strong effect on rankings across groups. The matched pair analysis is conditional on a shared empirical distribution and is descriptive. Temperature is applied to ordinary logits before mixing, and to refitted logits separately.
