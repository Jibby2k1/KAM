# A fixed blend can be optimal while a prefix gate still helps

Suppose a neural model assigns probability 3/4 to the correct next token for one kind of prefix and 1/4 for another. The reference model does the reverse. In this example the two prefix types occur equally often and each has a deterministic next token. A single weight of 1/2 minimizes the average log loss. Yet its slope is −1 in the first group and +1 in the second. They cancel exactly.

A gate that can tell the two prefix types apart **before seeing the next token** can change the neural weight to 17/32 in the first group and 15/32 in the second. Correct-token probability rises from 1/2 to 33/64 in both groups. The gain is log(33/32), about 0.03077 nats per token. Lean proves optimality of the original scalar and a conservative gain of at least 1/64 nat for this gate.

## What a useful feature must predict

Let J be a finite partition by information available at prediction time. Each group j has a distribution over possible prediction events, including outcomes. With neural and reference probabilities p and c for the realized token, define

$$
 m(x)=xp+(1-x)c,\quad F_j(x)=\mathbb E[-\log m(x)\mid J=j],\quad
 d_j=F'_j(a)=\mathbb E[(c-p)/m(a)\mid J=j].
$$

The baseline weight a is shared. If the weighted mean of d is zero, the supporting tangent proves that a minimizes the scalar loss over [0,1]. The group derivatives can still differ.

Let zⱼ predict dⱼ using only the prefix group. Use a new weight a−ηzⱼ, with 0 < η ≤ r²/2. Suppose the new weights are feasible and the mixture assigns probability at least r > 0 to each event both before and after the step. Then

$$
 \mathbb E[F_J(a)-F_J(a-\eta z_J)]
 \ge \frac{\eta}{2}\left(\mathbb E[d_J^2]-\mathbb E[(z_J-d_J)^2]\right).
$$

**A sufficient condition for a strict gain** is smaller mean squared error than always forecasting zero. If the scalar derivative vanishes in aggregate this beats every fixed scalar on the same distribution. For z=d the right side is η/2 times the conditional slope's second moment. A noisy or reversed forecast can fail even with substantial variation in d. The bound can be very small for rare targets.

## Where the bound comes from

The [scalar proof](../../blend-bound/proof/README.md) already establishes the loss derivative and supporting tangent. Applying that tangent at the new weight a+h bounds the gain below by −h times the new slope. The change in slope has an exact form,

$$
 h(L'(a+h)-L'(a))=\frac{h^2(c-p)^2}{m(a)m(a+h)}\le h^2/r^2.
$$

Average within group for the general bound −h dⱼ−h²/r². Substitute h=−ηzⱼ. Since η²/r² ≤ η/2, the gain is at least η zⱼ dⱼ−η zⱼ²/2. Completing the square gives the stated inequality. The demonstration uses r=1/4, η=1/32.

## Scope and verification

The proof uses finite groups, nonnegative weights, normalized within-group event weights, positive component probabilities and |c−p| ≤ 1. Group weights need only be nonnegative for the algebra and should sum to one for the expectation interpretation. Each group shares its step across all its outcomes. The quantitative bound holds at any feasible baseline. The stronger conclusion about every scalar uses exact aggregate stationarity. A development optimum need not be stationary under source shift. A fitted gate can be analyzed via its actual displacement h. The theorem neither assumes that the protocol optimizes this slope diagnostic nor asserts that entropy and divergence predict the slopes. Evaluating a forecast on the outcomes used to fit it cannot establish generalization.

[Gate.lean](Gate.lean) imports the existing Blend module. Run `sh proof.sh` with Lean and Mathlib 4.23.0 available and the sibling scalar study in place. The script builds the dependency in a temporary directory here. [audit.log](audit.log) records both file hashes, 17 imported scalar checks and 10 new checks under warnings-as-errors. Only propext, Classical.choice and Quot.sound occur.
