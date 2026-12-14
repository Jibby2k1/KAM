# What survives a single corrected update?

At the fourth subsequent training step, inheriting **only the weights** from the corrected update made prediction within the right group worse by 1.53 millinats per target. Inheriting **only the optimizer history** saved 1.93. Keeping both saved 0.51. That small net number hides two larger opposing changes. [Try the measured swaps](https://www.raulv.dev/KAM/results.html#optimizer-memory).

![Loss saved over subsequent training and the two order-averaged contributions](trajectory.png)

There are two ways of measuring a component. The interactive chart shows the result of transplanting it alone. The figure on the right averages its contribution when transplanted first and last. At lag four the weight contribution was −1.476 [−2.261, −0.644] and the optimizer contribution was +1.991 [0.842, 3.137] under the wider 60-comparison adjustment. Both use the same documents.

| After 64 further updates | Millinats saved per token | Adjusted 95% interval |
| --- | ---: | ---: |
| Within the correct group | +0.186 | +0.024 to +0.367 |
| Raw decoder | +0.089 | −0.057 to +0.247 |
| Common helper | +0.148 | −0.010 to +0.322 |
| Each copy with its own helper | +0.228 | +0.076 to +0.401 |

The four prespecified comparisons at lag 64 support a small remaining benefit inside the group and with each copy's own helper. Only the own-helper result remains positive under the broader 60-comparison adjustment. The within-group mean at lag 64 was negative for the intervention at update 256. The raw decoder advantage remains unresolved. Different interval outcomes alone do not prove that the readouts differ.


## Which part of AdamW carried the benefit?

AdamW stores a running average of gradients and another average of squared gradients. The first carries direction. The second influences the size of a step. We separately transplanted the weights and both averages, testing all eight combinations from the same intervention. Every overlapping trajectory matched the previous four-way experiment exactly at lags zero, one and four.

![The gradient average has the largest positive contribution after four more updates](credits.png)

| Component inherited from the corrected branch | Within-group saving after four updates | Adjusted 95% interval |
| --- | ---: | ---: |
| Weights | −1.479 | −2.086 to −0.859 |
| Gradient average | +2.119 | +1.232 to +3.032 |
| Squared-gradient average | −0.125 | −0.180 to −0.076 |
| Gradient average minus squared-gradient average | +2.244 | +1.315 to +3.202 |

These are millinats per original target. Each component kept its sign across all four combinations of the other two states, averaging over starts, settings, times and documents. The gradient average alone contributed between 2.057 and 2.173 depending on which other parts had already been exchanged.

This is an exploratory follow-up motivated by the earlier lag-four result. For each component we averaged its marginal contribution over all six transplant orders. Splitting the optimizer into two parts changes how interactions are divided, explaining the small difference from the two-component attribution. We used 50,000 paired draws over starts and documents with seed 81295 and adjusted both tails to 0.025/4. This measures what one altered update passed on over four steps. It does not establish that removing a component from AdamW improves training. [Contributions](credits.csv) · [Eight states](corners.csv), with bit 1 for weights, 2 for the first moment and 4 for the second. Losses and savings use millinats per target.

## Can we protect the new-versus-seen decision?

We removed the component of the update that most directly changed the training batch's average binary loss. The projection did its mathematical job. At update 512 its predicted binary loss change on that batch was less than 0.000001 millinats in absolute value. The actual cost was 0.008. On the held batch the cost was 0.247. The gradients' mean cosine was 0.193.

![Projection changes the group and token decisions in different directions](projection.png)

Against the unmodified update, projection saved 0.258 on the binary decision but lost 0.405 within the correct group. The net raw saving was −0.147 [−0.294, +0.004]. Against the detached baseline it was +0.009 [−0.115, +0.131]. It also lost to both controls with the same step length by 0.117 [0.021, 0.212] each, rounded. The proposed correction failed its four-way test.

The [worked example and 20 Lean statements](math/README.md) explain why this is possible. A change that leaves the training group's probability loss fixed to first order can still alter that loss on another batch. More importantly, the part removed may be doing useful work on the second question. Neither the proof nor this local experiment determines how a model trained with projection throughout would behave.


## Books reveal a split between confidence and ranking

On books, 30,319 of 38,400 targets had not appeared in the current prefix. Under the earlier per-model calibration fitted on separate abstracts, constant training lost 6.672 millinats per original target on these pieces. At a **shared raw scale**, the same model saved 8.783. This comparison changes the scale used to score both models. It cannot show which calibration will work on another publisher.

| New-piece contribution per original book target | Scale 0.8 | Raw scale 1 | Scale 1.2 | Reciprocal rank change × 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Constant vs detached | −0.120 | +8.783 | +18.837 | −0.586 |
| History vs detached | +1.314 | +11.139 | +22.132 | −0.517 |
| History vs constant | +1.435 | +2.356 | +3.295 | +0.070 |
| History vs position | +1.366 | +2.805 | +4.300 | −0.008 |

The first three columns are millinats saved. Higher is better throughout. History beat position on log loss at all three shared scales. The adjusted reciprocal-rank comparison between those two remained unresolved. Both constant and history training **lowered reciprocal rank** relative to detached training in all 16 starts, with adjusted intervals excluding zero. Multiplying logits by a positive scalar cannot change the order. A calibration fix alone therefore cannot restore ranking.

Why can probability improve while rank deteriorates? At raw scale the constant model lowered the centered target score by 56.680 millinats per new occurrence. It also lowered the log normalizer by 67.803, leaving a gain of 11.124 per new occurrence. An answer can move down a place yet receive more probability if competing alternatives lose enough mass. The decomposition gives an average accounting, without identifying which individual competitors changed.

![Book tests by temperature, rank and matched comparisons](inside.png)

After matching by target ID, position half and prefix-byte similarity, the constant model's raw improvement was still smaller on books by 9.94 millinats per matched event versus Reuters and 13.85 versus bills. Similarity alone had an unresolved effect within books. The match covers a subset of events. [Coverage and overlap](coverage.csv)


## What was held fixed

These are follow-ups on opened data. The [original one-step test](../one-step/README.md) found that correcting the odds between new and familiar pieces during training improved the decoder's choice inside the correct group. Here "new" means absent from the current prefix. The same ID may occur often during training.

**Persistence.** Start with 16 paired initializations, dot and radial attention, hard and transition-smoothed training targets. Before steps 128, 256 and 384 of the constant-helper run, make copies with identical parameters and optimizer histories. For one step, train the decoder with or without the shift, keeping the helper's own gradient fixed. Cross the resulting decoder weights and AdamW moments in a two-by-two experiment. Resume ordinary training with the helper active in every copy, using identical subsequent examples and teachers. Helpers are free to adapt independently after the edit.

At each lag compare ordinary corrected training to skipping that one correction. Use the same 32 abstracts (4,800 targets) apart from training. Raw means no helper at evaluation. Common uses the uninterrupted run's shift on both copies. Own allows each copy its own learned shift. The within-group score conditions on whether the target is new. Average the three intervention times and four settings equally. Uncertainty uses paired resampling of starts and documents, preserving all branches and times. The four primary comparisons are at 64 subsequent updates. Use 50,000 percentile draws with seed 81293 and tails 0.025/4.

To assign credit, write the four losses as A (skipped), W (corrected weights only), M (corrected moments only), and C (both). Changing weights first saves A−W. Changing them second saves M−C. Average those two savings, and repeat for moments. The resulting credits sum to A−C. This convention splits interaction equally. It does not make the mechanisms independent. A secondary family uses 60 simultaneous intervals across four scores, five times and three contributions with seed 81294. [Time course in millinats](path.csv) · [Settings](trajectory.csv)

**Projection.** At the detached endpoint compute the gradient g of the new-versus-seen loss on the current training batch. Let d be the displacement from detached to corrected weights. Remove the component of d along g. This gives the nearest displacement that preserves that training decision to first order. For zero gradient leave d unchanged. [Proof, counterexample and finite-step conditions](math/README.md). The held gradients enter only after edit construction. For raw prediction at update 512 compare with detached, full, full rescaled to the projected length, and a within-tensor shuffled-gradient control matched to the projected length. Require positive lower limits against all four references with the same crossed procedure as above. This is a separate comparison family. [Primary tests](primary.csv) · [Edit measurements](projection.csv) · [Per setting](settings.csv)

**Books.** The same 256 windows each from books, Reuters and bills contain 150 targets per window. B, C, R and P stand for detached, constant, history and position-only helper training. For new targets, center scores over all eligible new pieces. Loss saved is the gain in centered target score plus the decrease in the centered log normalizer. A common positive multiplier changes confidence and leaves ordering unchanged. Reciprocal rank is one divided by one plus the number of eligible scores strictly above the target.

Match new occurrences across sources by exact target ID, prefix half and whether an earlier piece started with the same byte. Sample equal counts per matched cell without replacement (seed 180012). This controls some spelling and frequency differences. It does not establish semantic similarity. Within books, compare prefix similarity at matched ID and position half, then frequency tier at matched position half, similarity and byte-length class.

The 32 tests share 50,000 paired bootstrap draws over starts and works or bill components (seed 180013, tails 0.025/32). Require an interval excluding zero and at least 13 of 16 starts agreeing. Matched comparisons additionally require 100 events and 16 independent units per side with defined resampled ratios. The matches themselves are fixed. [Tests](tests.csv) use per-original-target contributions on books and per-matched-occurrence differences for matches. [Descriptive components](summary.csv) are per new occurrence. Losses in these two files use nats. Neither source comparisons nor temperature checks establish causation by the tokenizer.
