# Can the predicted words improve Adam?

**The proposed optimizer failed its test.** Computing the exact information in a model’s word distribution helped against one tightly constrained version of Adam. It failed to beat simpler alternatives. When we let all directions change predictions as much as ordinary tuned Adam did at each step, the remaining differences were small and uncertain.

![The gap between constrained updates and ordinary Adam shrinks when every direction uses Adam’s observed sequence of changes in prediction.](../demo/gate-optimizer.png)

## What is worth learning from an unobserved word?

A decoder and a memory may agree that the next word is probably in memory, but disagree about *which word*. Suppose they assign 80% and 100% to the set respectively. If both give the same relative odds to every word inside the set, the exact word tells the gate nothing beyond membership. If one predicts almost entirely *glass* and the other mostly *paper*, seeing the word can teach the gate much more. Can we use that difference when choosing an update?

In the [reweighted mixture](MATCHED_GATES.md), let $p$ be the decoder distribution, $h$ the memory distribution on set $S$, $g$ the gate probability and $q=(1-g)p+gh$. Write $m=q(S)$, $d_i=q_i/m$ on $S$, and $r_i=gh_i/q_i$. For a gate logit with features $x$, the gradient of negative log likelihood at the observed word $y$ is $x(g-r_y)$. Its square at that label can be very different from the average square under the model. See [Kunstner, Hennig and Balles on the empirical Fisher](https://arxiv.org/abs/1905.12558) and [Hwang’s FAdam](https://arxiv.org/abs/2405.12807) for related distinctions and a different optimizer based on an empirical diagonal.

By the [posterior variance identity](GATE_INFORMATION.md), the information from the full token is $F_T=\operatorname{Var}_q(r_Y)$. To separate membership from word choice, condition on the binary event $Y\in S$. The conditional means are $g/m$ on a hit and zero otherwise. The variance of these two means gives $F_E$. The remaining within-hit variance gives a chi-squared divergence weighted by $g^2/m$.

$$
F_E=\frac{g^2(1-m)}m,\qquad
F_T-F_E=\frac{g^2}m\sum_{i\in S}\frac{(h_i-d_i)^2}{d_i},\qquad
0\le F_E\le F_T\le F_C=g(1-g).
$$

The final bound follows by imagining we observed the component itself. This exact ordering is about information in an observation. It offers no ordering of optimizers. For example, multiplying every diagonal entry by the same positive number barely changes the direction after square-root scaling when epsilon is negligible. Matching step lengths can then remove almost the entire change.

![The token and membership directions become nearly parallel along a common Adam path.](../demo/gate-angles.png)

Along shared batch-Adam states the angle between token and membership updates fell from about 3.65° to 0.68°. This measures a direction at a shared point. Independently trained parameters can follow different paths.

## The one-pass test

Freeze the decoder and memory distribution. Update only the 14 gate coefficients, starting from zero. Pair three fitted decoder seeds with the same order of 109,449 fit tokens from 128 FineWeb-Edu hosts. Use 128 minibatches from a single permutation (PCG64 seed 731940), 57,173 separate calibration targets on 64 hosts and **53,999 diagnostic targets on 64 other hosts**. The diagnostic panel was already open. All tokens counted, including 15,794 misses.

Keep bias-corrected first and second moments with decay factors 0.9 and 0.999, and epsilon $10^{-8}$. The first moment always uses the labeled gradient. Change only the input to the second moment.

| Direction | Second moment input per coordinate |
|---|---|
| Batch Adam | Square of the minibatch mean gradient |
| Empirical | Minibatch mean of individual squared gradients |
| Membership | Mean of $x_j^2 F_E$ |
| Component | Mean of $x_j^2 F_C$ |
| Token | Mean of $x_j^2 F_T$ |

All use a diagonal square-root denominator. This differs from applying an inverse Fisher matrix. Each direction uses a scalar line search to match the mean forward KL from old to new word probabilities on the current batch to $2\times10^{-6}$ nats. All 1,920 updates met the target within $10^{-6}$ relative error. A separate ordinary Adam control used no such constraint. Calibration chose 0.10 from 0.003, 0.01, 0.03 and 0.10 for every seed.

Positive gain means the token direction reduced log loss, in millinats per total diagnostic token. The test required **at least 0.5 in every seed and a positive lower interval endpoint against each of five controls**. Intervals use 4,000 paired resamples of whole hosts, carrying seeds together and recomputing the token denominator.

| Control | Control perplexity | Token gain | Paired 95% interval | Pass |
|---|---:|---:|---:|---|
| Batch Adam | 25.9273 | +1.229 | [0.752, 1.705] | Yes |
| Empirical | 25.8967 | +0.051 | [−0.051, 0.150] | No |
| Membership | 25.8935 | −0.076 | [−0.142, −0.009] | No |
| Component | 25.8815 | −0.540 | [−0.804, −0.277] | No |
| Tuned ordinary Adam | 25.4826 | −16.069 | [−18.789, −13.620] | No |

Token perplexity was 25.8954, down from 27.2028 at initialization. Against batch Adam the gain split into +3.517 on hits and −2.288 on misses per total target. The multi-pass stationary fit reached 25.468 with different resources. The one-pass comparison does not establish a better final solution.

## Two exploratory controls

**How far did predictions move?** Ordinary Adam accumulated 0.05063 nats in the sum of batch KL values on average, about 198 times the constrained total of 0.000256. It spent 58.6% by step eight. We replayed its actual sequence separately for each seed, keeping each direction’s own gradients and moments. The batch direction reproduced the original coefficients and diagnostic scores. The token direction reached 25.48138 perplexity against 25.48263 for batch Adam. The gain fell to +0.049 [−0.052, 0.137]. Against empirical, membership and component the corresponding gains were +0.020, −0.021 and −0.061. Each interval crossed zero. This leaves small effects unresolved.

**When did predictions move?** Keep the same larger sum per seed. Either spend it uniformly or reverse the 128 recorded KL targets while keeping the minibatches in their original order. Compare both with the recorded order. This changes how each step interacts with its minibatch and the preceding trajectory.

| Perplexity after 128 steps ↓ | Small constant | Larger uniform | Recorded order | Reversed order |
|---|---:|---:|---:|---:|
| Batch Adam direction | 25.9273 | 25.5040 | **25.4826** | 26.0791 |
| Token direction | 25.8954 | 25.5058 | **25.4814** | 25.7567 |

![Reversing Adam’s sequence increased loss in all three seeds for both directions. Open circles show the size of each effect.](../demo/gate-timing.png)

For the batch direction the uniform increase alone gained **16.460** [13.867, 19.335] millinats. The recorded allocation gained another **0.838** [0.397, 1.326]. For the token direction the corresponding gains were 15.160 and 0.958. The recorded order beat its reversal in all three seeds for both directions. Under reversal the token direction’s pooled gain over batch Adam was +12.439 [10.035, 14.994], yet its three seed effects were **+43.843, −0.226 and −6.299**. Host intervals condition on the fitted seeds. They cannot measure uncertainty from training new models.

These post hoc intervals are unadjusted. A sum of KL values measured on changing batches is neither the divergence between endpoint models nor a compute budget. The recorded schedule requires an earlier complete training run. The evidence supports a diagnosis of this gate on this sample. It gives no general optimizer advantage and no test of updating the underlying language model.

[Original scores and movement](GATE_ADAM_RESULTS.json) · [Replay](GATE_SCHEDULE_RESULTS.json) · [Timing controls](GATE_TIMING_RESULTS.json) · [Optimizer plots](gate_optimizer_plot.py) · [Timing plot](gate_timing_plot.py) · [CPU examples](gate_example/README.md) · [Related six-weight learning study](ONLINE_FISHER.md)
