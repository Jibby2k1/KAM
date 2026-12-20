# When a small change predicts the wrong sign for a large move

[How memory changes the learning signal](../../readout/) · [Measurements](summary.csv) · [Axis matching](distances.csv) · [Paired starts](starts.csv)

A move in parameter space can look big without changing what a model predicts. We asked whether the earlier sign reversal survives when we match changes in the reader’s predictions.

![Sign of the joint change on the two readers at different scales](geometry.png)

Write $D$ for the memory-assisted loss minus the ordinary loss of the same frozen model. Starting at ordinary weights, move the output matrix by fraction $w$ and everything else by fraction $b$ toward a model trained with memory. Measure how the effect of one move changes when the other move is present.

$$K=D(b,w)-D(b,0)-D(0,w)+D(0,0).$$

Positive means the joint move raised the difference in losses by more than the two separate effects added together. This measures an interaction. Its sign alone cannot rank the models.

| Dot reader, millinats per byte | K |
|---|---:|
| Full move toward mixed training | +0.31290 |
| Shortened by parameter distance | −0.02941 |
| Shortened by centered logit distance | −0.03009 |
| Shortened by Hellinger distance | −0.02507 |
| Full move toward uniform reweighting | +0.04044 |

The control matches the training weight total on eligible tokens at each update. We matched the **length** of each separate move to the corresponding control move. Their directions can differ. Centered logits give equal weight to each vocabulary entry. The squared Hellinger distance is half the squared Euclidean distance of square-root probabilities. If logits change by $tu$, then its leading term is $t^2\operatorname{Var}_p(u)/8$. To see why, differentiate the square root of each probability. Its derivative at zero is $\sqrt{p_i}(u_i-\mathbb E_p u)/2$. Squaring, summing and halving gives the formula. This connects small changes to local Fisher geometry.

Using 256 calibration prefixes from 63 training hosts, we matched each of two axes for two readers, six starts and two distance rules. The maximum relative discrepancy on another 1,024 prefixes from 251 disjoint training hosts was 5.71%, below the 15% tolerance. Both rules reproduced the reversal in every reader and start and each of four blocks averaged over starts. The sign check used all targets in four blocks of 16,384 bytes. Earlier parameter-length checks on other windows had motivated this test. At step sizes 1/16, 1/64 and 1/256, the normalized dot interactions were −0.649, −0.692 and −0.702 millinats per byte per squared fractional move.

A one-token lookup and a wrong-key rotation each missed the full sign rule. The rotation preserved vote totals and coverage but had only 47 hits, compared with 1,203 using real keys. On a miss, the mixed probability of the target is always 85% of its ordinary probability, so that loss difference is constant and cancels in K. The rotation is a weak control for specificity. [Recomputation](replay.log) covered both readers on the first paired start.

These examples were available to the model during training. The comparison describes scale sensitivity. It establishes neither optimization cycles nor predictive transfer.
