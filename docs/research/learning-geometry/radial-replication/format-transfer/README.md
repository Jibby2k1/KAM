# Does a rare-token correction travel?


One rare-token adjustment fitted on news and medical text reduced loss on books, software manuals and project reports in both architectures. It beat global calibration alone, a random group of the same size and a continuous frequency adjustment in all six comparisons each. Collapsing whitespace roughly halved the savings on manuals and reports. The correction reallocates probability between rare and common tokens while preserving rankings within each group. The study establishes no advantage for radial attention over dot attention.

![Transfer effects across sources and controls](transfer.png)

## A striking gain with a narrow explanation

On the development documents, rare tokens occurred at 0.268% of positions. Across the 18 aligned-teacher fits, the globally calibrated decoder assigned them just 0.00199% probability on average. Fitting one constant per model closed this gap on development data. That constant was frozen before scoring the other sources.

On software manuals, dot-attention perplexity dropped from 828.22 to 634.60, a 23.4% reduction. Since the tokenizer and text were identical across these two scores, we can also express the effect as a saving of 0.1735 bits per byte, about 4% of the original coding cost. The adjusted interval was 0.1555 to 0.2040 bits per byte. This is the effect of a change to output scores. It requires neither retraining nor better ranking within the rare group.

All nine paired starts favored the correction over global calibration in every native source and architecture combination. A stronger claim about the training method failed. With the same kind of rare correction fitted separately for every model, the aligned teacher beat uniform smoothing on books and reports. On manuals, uniform smoothing won for radial and the dot result was unresolved. The correction transfers more consistently than the training method.

## What whitespace changed

The native manual excerpts contained 15,722 rare targets. Collapsing whitespace left 7,722. The correction saved 173.49 bits per 1,000 original bytes with native whitespace and 84.40 after collapse for dot attention. Dividing by the normalized byte count instead gives 87.85 for the second value. The registered interaction of 89.09 bits per 1,000 original bytes had an adjusted interval of 85.39 to 93.06. Reports showed a smaller interaction of 7.88 bits per 1,000 original bytes. All four interaction tests passed. Both book renderings gave identical scores.

A follow-up calculation separates two terms exactly. If the bias is b, each observed rare target contributes b nats of gross savings. Every position also incurs a normalization cost of log(1 + (exp(b) − 1)p), where p is the original probability of the whole rare group. Subtract the costs from gross savings. This follows from the [group-bias identity](../rare-token-loss/bias.md).

On dot manuals the extra rare targets contributed 89.39 bits per 1,000 original bytes and the difference in normalization costs removed 0.30. The same count calculation came within 0.4% of each of the four observed interaction estimates. This [post hoc accounting](accounting.csv) explains the measured difference for these fixed models. It does not make test target counts available to a predictor. Token boundaries and input histories also changed.

The full native panels comprise 888,100 next-token predictions per fit across 3,072 excerpts. All 54 runs reproduced the prior training traces and development calibration. Eight HPG L4 jobs took 8,369 GPU seconds combined. [Verification log](independent.log).

## Full native excerpts

Values in bits per scored byte. Lower is better. C uses the aligned teacher, L hard labels and U uniform smoothing. B adjusts global confidence, R adds the rare intercept, S adds a random-group intercept and F uses continuous rarity. The last two columns show perplexity for C before and after the rare adjustment.

| Source | Model | CB | CR | CS | CF | LR | UR | CB PPL | CR PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Books | dot | 2.7601 | 2.7277 | 2.7601 | 2.7593 | 2.7360 | 2.7387 | 227.00 | 213.00 |
| Books | radial | 2.7507 | 2.7184 | 2.7508 | 2.7498 | 2.7299 | 2.7317 | 222.88 | 209.14 |
| Manuals | dot | 4.3778 | 4.2043 | 4.3778 | 4.3748 | 4.2360 | 4.1851 | 828.22 | 634.60 |
| Manuals | radial | 4.3936 | 4.2202 | 4.3936 | 4.3899 | 4.2451 | 4.1826 | 848.53 | 650.23 |
| Reports | dot | 2.1644 | 2.1483 | 2.1643 | 2.1635 | 2.1548 | 2.1591 | 127.26 | 122.77 |
| Reports | radial | 2.1547 | 2.1387 | 2.1547 | 2.1537 | 2.1485 | 2.1498 | 124.53 | 120.16 |

## Registered comparisons

A win requires the aligned teacher with the rare intercept to beat the listed control. The interaction tests whether the rare adjustment saves more bits on the native version. The table counts model and source combinations.

| Comparison | Wins | Unresolved | Losses |
|---|---:|---:|---:|
| CB | 6 | 0 | 0 |
| CS | 6 | 0 | 0 |
| CF | 6 | 0 | 0 |
| LR | 5 | 1 | 0 |
| UR | 4 | 1 | 1 |
| interaction | 4 | 0 | 0 |

## What moved between sources?

A model trained on news and medical windows can encounter an unfamiliar token because a manual uses line breaks or code punctuation. We asked whether a single correction learned on separate news and medical documents would help the standalone model elsewhere. In the [earlier analysis](../rare-token-loss/README.md), rare tokens drove a large perplexity difference. This experiment holds the learned corrections fixed across three different collections.

The same decoder can now be scored four ways. Each starts with an inverse temperature selected per fit on 1,024 development windows. Only one additional number may change.

| Code | Additional adjustment |
|---|---|
| B | None |
| R | Raise or lower the scores of all 208 tokens with fewer than ten appearances among 4,915,200 training targets |
| S | Do the same for 208 token IDs sampled without replacement, fixed across runs |
| F | Scale a continuous logarithmic rarity measure from zero for the most frequent token to one for unseen tokens |

The extra number minimizes development loss within [−10, 10]. For any fixed feature f of token IDs, shifting logits by b times f gives a loss derivative equal to the mean predicted feature minus the mean feature of the recorded targets. Differentiating again gives the mean predicted variance of f. It is nonnegative, so bisection can find the minimum. The [earlier group-bias proof](../rare-token-loss/bias.md) covers binary features. The random control matches the number of affected IDs. It need not match the probability mass of that group.

We replayed nine starts for each architecture and training condition. L uses only recorded targets. C gives 10% weight to a count table conditioned on the current token and fitted outside the window's document fold. U distributes that 10% uniformly across all 2,046 IDs. Both C and U use this instruction only in the first pass. The second pass uses hard labels everywhere. Each model saw 9,830,400 targets in total. All transfer results use the second checkpoint. No table lookup or calibration on transfer labels occurs at test time.

## What is paired?

We took one excerpt per family from three archives previously scored in a separate project. They are new to this decoder comparison. We screened full document digests, proxy families and 32-token sequences against the named training and evaluation windows. This check cannot exclude semantic overlap or establish independent authorship. The panels use 1,024 families each.

| Collection | Family proxy | Changed by whitespace normalization | Native targets | Normalized targets |
|---|---|---:|---:|---:|
| Gutenberg book extracts | Author surname | 0 | 276,359 | 276,359 |
| npm README files | Maintainer and package | 1,024 | 368,852 | 325,725 |
| CORDIS project reports | Project and coordinating organization | 574 | 242,889 | 241,780 |

Book extraction had already collapsed whitespace. Scoring both copies checks numerical identity. Manuals preserve the available extracted formatting. Reports use text after HTML removal. The paired transformation replaces whitespace runs with single spaces, retaining all other characters. All pairs share the first token. We exclude that token from the loss and byte count and score every subsequent token using at most 150 earlier tokens from the same excerpt. Sliding windows reset positions and marker spans. [Scores](scores.csv) include the first 150 predictions separately. With a fixed token budget those two prefixes can cover different text.

## Decision rule and uncertainty

Each primary comparison uses summed loss converted to bits and divided by the number of scored native bytes. For formatting, subtract the savings in bits after normalization from the native savings in bits, then divide by the native byte count. [Worked example and Lean verification](format.md) explain why subtracting separately normalized rates can reverse the sign.

We drew 120,000 paired bootstrap resamples over nine starts and 32 blocks of 32 families per source, retaining both renderings and all arms together. Two-sided percentile bounds adjust for 34 comparisons by Bonferroni. Passing requires a positive lower limit and at least eight favorable starts. The rule for broad transfer requires R to beat both B and S across every source and architecture under C. The other controls each require six wins. The whitespace interaction must pass on both manuals and reports for both architectures. No comparisons test one attention geometry against the other.

[Protocol](PLAN.md) · [Exposure counts](inventory.csv) · [Adjustments](offsets.csv) · [All comparisons](tests.csv) · [Paired formatting](format.csv) · [Independent verification](independent.log). Reproduction requires private text inputs and earlier fit receipts.
