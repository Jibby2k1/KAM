# When can a smaller edit rescue prediction?

**An improving common positive scale exists exactly when the average centered edit of the observed target is positive.** A negative average means every positive scale makes the fixed predictions worse. At zero average, a strict improvement is impossible. A positive average guarantees improvement for all sufficiently small positive scales.

## A decision from one pass

For one prefix, restrict attention to the token IDs absent from the visible passage. Let p be the positive normalized conditional distribution over those IDs, y the observed absent target, and d a fixed vector of edits to their scores. Take a common multiplier b and define

$$q_i(b)=p_i e^{b d_i}/Z(b),\qquad Z(b)=\sum_i p_i e^{b d_i}.$$

For example, suppose A and B have conditional probabilities 0.75 and 0.25. The edit adds one unit to A and zero to B. The expected edit under p is 0.75. If A is the target its centered edit is +0.25, while B gives −0.75. If the two targets occur equally often under these same conditions, the mean is −0.25. A step of 0.2 therefore costs **at least 0.05 nats** per such target. Smaller positive steps can approach zero cost without ever improving the mean.

For one row the log loss saving obeys

$$\log(q_y(b)/p_y)=b\left(d_y-\sum_i p_i d_i\right)-D_{\rm KL}(p\Vert q(b)).$$

Indeed the divergence equals the log normalizer minus the scaled expected edit. Nonnegativity gives a linear upper bound. The bound and the saving have the same derivative at zero. Summing with fixed nonnegative weights preserves both properties, giving the criterion above.

## What Lean verifies

[Tilt.lean](Tilt.lean) proves the normalized tilt, exact divergence identity, nonnegativity, single-row and aggregate derivatives, upper bound, strict harm for negative slope, and both directions of the positive-scale criterion. The decisive statements are `Tilt.strictlyWorse` and `Tilt.existsBetterIff`. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The [audit](audit.log) checks 17 declarations with warnings as errors against the exact standard axiom list.

Each row can have its own finite candidate type. Use one row per absent target and weight it by the inverse of the total target count to obtain contributions per target. This interpretation assumes the output correction holds the total absent probability fixed and leaves every familiar probability unchanged. Under that condition familiar targets contribute zero and the ratio of full probabilities on an absent target equals its conditional ratio.

The criterion concerns a fixed finite sample with fixed base predictions and edit directions. The theorem does not certify numerical inputs, verify the fitted models, select a scale for independent data, or exclude improvements from context-dependent scales or retraining.

## When the direction reverses

![Initial slope and full edit over four training passes](tilt.png)

We replayed the [conditional readout](../conditional-training/README.md) on the same 256 windows per source, 150 targets each, 16 starts for each model. Savings are averaged over all targets, with zero on familiar ones. For dot on abstracts at pass one, the slope was +3.42 millinats per target and the full saving was −10.20. A small enough positive step could help. After pass two the slope was negative. At the last pass it was −10.66, so even at quarter strength the loss must rise by at least 2.66 millinats. We measured a rise of 3.28. The radial model showed the same change in sign. The base predictions also changed between passes.

[Trajectory](trajectory.csv) · [Final tests](tests.csv) · [Chart script](draw.py)

## Does the passage matter?

At each pass, average the proposed edits over every position of the original 4,096 training windows before applying any mask. Subtract that fixed vocabulary vector from each edit. The two slopes add exactly because centering and averaging are linear. The finite changes in loss need not add. For the reported credits we average each part's incremental saving over both addition orders.

![Training mean and remainder](components.png)

From pass one to two on abstracts the slope of the remainder fell by 11.19 millinats for dot and 11.37 for radial. The fixed part changed by +0.54 and +0.46, both uncertain. A small fixed contribution does not rule out preferences shared by one domain.

At the final pass exchange edits between neighboring documents in each panel at the same token position. Keep the receiving model's probabilities and mask. The table shows how much the correct pairing saves against the exchanged pairing, in millinats per target. A negative number means the foreign update did less damage. Neither pairing is guaranteed to improve on zero.

| Source | Dot | Radial |
|---|---:|---:|
| Reuters | +9.23 | +8.94 |
| BillSum | +10.67 | +10.63 |
| Books | −25.37 | −26.35 |
| Abstracts | −7.15 | −7.85 |

All eight exchange contrasts passed the adjusted rule. Both model families show the reversal. The result demonstrates dependence on pairing and leaves the cause open.

[Components](components.csv) · [Contrasts](components-tests.csv) · [Chart script](components.py)

The first study tested 16 final slopes and savings. The second tested 40 contrasts covering final component slopes, exchange savings and changes in component slopes from pass one to two. Each used 100,000 paired resamples of starts and document groups with percentile tails 0.025 divided by family size, 13 or more consistent starts and sign stability under every group deletion. The second study kept pairs together, joining related bills into 120 blocks and using 128 pairs elsewhere. Reuse of panels and possible dependence across windows limit generalization. Both studies used 32 L4 jobs each, consuming 1,070 and 1,160 GPU seconds. Each reproduced the prior model and head signatures and evaluation results.

## Separate dot validation on screened works

Of the controls in the earlier study, only protected dot W qualified on both development sources. The locked comparison uses this one readout and the ordinary dot base. W gives a new target 1.25 times its ordinary training weight. At evaluation both models retain identical familiar token probabilities up to rounding. Training uses the same 16 starts and data. The head adds 35,808 parameters. Other heads replayed for identity checks and were excluded from the new comparison.

We screened later members of the Reuters-21578 training archive in a previously fixed hash order and the federal test split of [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f). Prior work identities, title families, repeated spans and near duplicates were screened before prediction. Only 187 of 3,269 bills passed. Filtering changes the population. The two new panels share no 16-token sequence. Shorter overlaps exist with training, and related subjects, tokenizer exposure and earlier use elsewhere remain possible. Independent preprocessing checks reproduced both panels. No claim of chronological separation follows.

Each work contributes 150 targets. Resample 16 starts and intact document groups independently, pairing both predictions throughout. The 100,000 resamples use tails of 0.0125 for two sources. Require a positive lower bound, 13 positive starts and positive saving under every group deletion in both sources. Reuters has 256 groups and the 187 bills form 186 groups. The 16 jobs took 405 L4 seconds including replay checks. The validation uses the same trained models on different works.

**The validation rule failed.** Savings in millinats per target were +0.772 [−0.131, 1.655] on news and +0.758 [−0.331, 1.805] on bills. Both intervals include zero despite 16 and 14 positive starts and consistent single-group deletions. Accuracy fell slightly on both. See [aggregate results](confirmation.csv) and the [scorecard](../../BENCHMARKS.md). This is evidence about the reweighted dot control only.
