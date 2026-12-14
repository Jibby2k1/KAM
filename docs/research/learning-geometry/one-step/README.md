# One-step causal test on opened abstracts

At update 512 the corrected decoder saved 0.660 millinats per target [0.456, 0.869] on prediction within the correct group relative to the identical model taking one detached update. Restoring the second feed-forward update alone saved 0.318 [0.185, 0.463]. Removing it cost 0.313 [0.180, 0.459]. Restoration beat its permuted direction by 0.318 [0.186, 0.463]. All four paired intervals passed the preregistered local test. The block recovered 48.2% of the average saving by itself. Its complement also helped. The interaction, restoration minus removal, was 0.00456 millinats. The block is neither necessary for any benefit nor shown to be uniquely specialized.

![Linearized vs measured change and the block edits](intervention.png)

All 256 nonzero comparisons of training policy, query, start and checkpoint gave the predicted positive sign. These share examples and training paths. The linear approximation overestimated gains by 0.957 millinats on average at update 128 and 0.013 at 512. See [paired means](steps.csv) in micronats per target. The raw gradient sign is reconstructed before clipping. The prediction uses the actual AdamW displacement and conditional gradient evaluated at the detached endpoint. The [formal example](math/README.md) explains why this agreement was an empirical question.

## What does that gain buy in ordinary prediction?

At step 512, the raw decoder lost 0.505 millinats per target on the decision between new and seen. That consumed about 76% of the 0.660 gain inside the correct group. The same trained helper at inference reduced the cost to 0.181. Both copies used exactly the same helper for this comparison.

| Overall saving at update 512 | Millinats per target | Adjusted 95% interval |
| --- | ---: | ---: |
| Raw decoder | 0.155 | −0.112 to 0.418 |
| With helper | 0.479 | 0.236 to 0.716 |
| FF2 restored alone, with helper | 0.196 | 0.040 to 0.355 |
| Cost of removing FF2 change, with helper | 0.190 | 0.034 to 0.350 |

![The binary decision costs more without the helper](balance.png)

[Measured edits in millinats](balance.csv) · [Try the comparison](https://www.raulv.dev/KAM/results.html#one-step). All prior conditional outcomes replayed exactly. The raw interval spans zero. The experiment does not establish that keeping the helper improves a full training run.

## Why do books behave differently?

We held the probability of a new piece fixed at the baseline forecast for every model. This removes the group decision from the comparison. The table gives average within-group savings in millinats per **original target**, split by which group contains the correct piece. Each source has 256 previously examined windows of 150 predictions. Models use their own temperature fitted on separate abstracts. No helper remains at prediction time.

| Training comparison | Source | New | Seen | Sum |
| --- | --- | ---: | ---: | ---: |
| Constant vs detached | Reuters | −0.646 | 4.080 | 3.434 |
| Constant vs detached | Books | −6.672 | 4.403 | −2.269 |
| Constant vs detached | Bills | 0.620 | 3.709 | 4.329 |
| History vs detached | Reuters | 0.313 | 4.082 | 4.395 |
| History vs detached | Books | −5.768 | 4.386 | −1.382 |
| History vs detached | Bills | 1.432 | 3.391 | 4.823 |

![Effects on new pieces across attention and label choices](bookgap.png)

History beat constant and position-mean features for new pieces in all four settings on every source. It did not clear the position-only control. On books, history, constant and the scalar reduction all hurt new-piece prediction against the detached baseline in all four settings. Seen and combined columns are descriptive.

Could books simply have a harder mix of pieces? Split new targets by training frequency (top 512 versus the rest), byte length (one versus multiple) and position (first versus last 75). For constant training, the book minus Reuters difference in savings was −6.03. Multiplying changes in cell shares by average cell savings gives **+9.15**. Multiplying changes in cell savings by average shares gives **−15.18**. The mix actually cushioned the within-cell deficit under this decomposition. These coarse cells leave many textual differences uncontrolled. This cannot identify a tokenizer cause.

[72 tests](tests.csv) · [Cell counts and effects](cells.csv) · [Book differences](books_minus.csv). B is detached, C constant, D projected scalar, R prefix history, M position means and P position-only. H uses hard labels and S uses smoothed targets. CSV losses are in nats. We used 100,000 paired bootstrap draws over starts and works or bill components, adjusting each tail to 0.025/72. Each new-piece decision also requires 13 of 16 starts, every leave-one-cluster-out mean and the equal-cluster mean to agree in sign. A source claim requires all four settings. The six-arm replay matched 90 prior arrays per index and five previously scored arms. The scalar had no earlier source score for comparison.

## What changed in one step?

Assume the target belongs to group G, either new or already seen in the prefix. The training helper adds the same scalar to every new logit. This changes the odds between groups. It cancels when we divide a token probability by the probability of its own group. The identity is exact at **fixed decoder parameters**.

$$ -\log p(y) = -\log p(G) - \log p(y\mid G). $$

Why could the second term change at all? A new mass allocation changes the gradients sent back through shared weights. Reusing those weights on another example can then change the ordering and relative odds of two pieces inside the same group. We intervened on the update to test that mechanism.

### Paired design

Start from the same pre-update decoder, AdamW moments and helper. Branch at updates 1, 128, 256, 384 and 512. In both copies train the helper on shifted scores. In one copy the decoder also receives the shifted loss gradient. In the other it receives ordinary cross-entropy. Keep the training batch, teacher, auxiliary paths and clipping rule fixed. Clipping factors may change. Verify the helper finishes at identical weights. Replay the full uninterrupted training trajectory against archived signatures, traces and scores. Update 1 has zero shift and gave identical outcomes.

Evaluate on the same 32 development abstracts from the [gradient study](../scalar-feedback/README.md), 4,800 targets. These are held apart from fitting but previously examined. Use 16 paired starts, dot and radial queries, hard labels and transition smoothing. Take the equal mean over the four settings. Use the detached decoder after its step as baseline. Positive means lower loss with the edit. The linear prediction is minus the conditional gradient there dotted with the actual parameter displacement between branches.

Restore only the second feed-forward block (FF2), only the rest, or both. Compare with a fixed random permutation of FF2 displacements within each tensor, matching movement size. Also inspect the first feed-forward block, second attention block and output projection. Negative and double doses extrapolate the entire displacement. They are artificial interventions.

For each of two sequentially specified families, resample starts and documents independently with replacement while keeping branches and configurations paired. Use 50,000 draws and Bonferroni-adjusted two-sided 95% percentile intervals across four contrasts per family. Seeds 81291 and 81292. Family two was specified after seeing family one. Other checkpoints and doses are descriptive. The two families use the same documents. Neither is a replication on fresh text.
