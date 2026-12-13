# What a shuffled teacher isolates

Imagine freezing the decoder and looking at one source and one document fold. A teacher assigns a distribution over possible next tokens to each training position. We can preserve every teacher row and move it to another position. What changes in the loss?

Write $z_i$ for the vector of logits, $T_i$ for the conditional teacher and $U_i$ for the control. Bars denote averages over the same $n$ positions. Define the scalar $C(T,z)$ as the sum over vocabulary entries of the empirical covariances, with divisor $n$.

$$
C(T,z)=\frac{1}{n}\sum_i (T_i-\bar T)^\top(z_i-\bar z).
$$

At fixed scores, the log partition cancels because the targets each sum to one. The control's mean cross-entropy minus the conditional teacher's mean cross-entropy is

$$
\Delta(z)=C(T,z)-C(U,z)+(\bar T-\bar U)^\top\bar z.
$$

* **Permuted rows** preserve the mean exactly. Only the difference in covariance remains. A particular shuffle can still have nonzero covariance. Excluding same-document matches can affect this residual.
* **A common row** such as a unigram or a uniform distribution has zero covariance. Unless that row equals the mean of the conditional distributions, the experiment also changes the mean target. In particular, the empirical unigram in the other folds need not equal the mean teacher in this fold.
* **Moving the scores** by any $a v$ changes the balanced contrast by exactly $a[C(T,v)-C(U,v)]$. This applies even for a large step in logit space. Giving all rows the same vocabulary bias cannot change that contrast.

For a shared 90% hard target and 10% teacher, multiply the contrast by 0.1. The proof applies to equally weighted complete groups evaluated at common parameters. Minibatches may be unbalanced, and scores change between steps. A trajectory under AdamW, a benefit on new text, or a particular hidden mechanism requires separate evidence.

[Covariance.lean](Covariance.lean) uses sums throughout, so the displayed mean identities divide both sides by $n$. The Lean file proves the soft-target loss decomposition, permutation and common-row cases, and exact displacement for balanced controls. The 90/10 scaling and bias example are algebraic consequences. [Audit](covariance.log) records Lean 4.23.0 with warnings treated as errors and all ten axiom checks.
