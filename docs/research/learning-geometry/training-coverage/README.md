# What can the same training budget buy?

The clearest improvement was in how we used the training text. Both local decoders improved when the last pass introduced new documents. In a separate test that fixed the document counts, both also improved when we alternated cohorts. All 16 paired seeds favored the second schedule in each of the eight primary comparisons. These findings apply to the tested budgets, panels and training procedure.

![Two training schedules and perplexity improvements](coverage.png)

## What changed?

Every fit used 512 updates, with 32 windows per update and 150 next-token targets per window. This gives 2,457,600 target exposures. The model is a width-192 local causal decoder with two layers and three heads per layer. We use the fixed dot and radial rules of the [exposure crossover](../exposure-crossover/) with identical initial weights, optimizer settings, order indices and learning-rate schedule within paired starts. The input tokenizer and spelling features stay fixed. The radial rule adds a squared-key-norm penalty to the dot score. This is a small language-model experiment.

We keep 3,072 common windows in each pass. A and B each stand for another 1,024 documents, half news and half bills. Each letter describes which of these cohorts appeared during one pass. Every evaluation document is absent from both A and B and from the common training set.

* **Coverage.** AAAA and BBBB each show the model 4,096 distinct windows. AAAB and BBBA show it 5,120. This changes both coverage and the timing of the appearances.
* **Order.** AABB and BBAA use exactly the same documents, counts and first and final cohorts as ABAB and BABA respectively. Only the middle two passes exchange assignments. This measures order under the existing optimizer schedule. The contrasts have different baselines and cannot be added.

## Native predictions on the held documents

NLL savings are in millinats per target with approximate adjusted 95% intervals. Positive favors broader coverage or alternation. Perplexity is exp(mean NLL) over the balanced assignments and starts. The table uses unedited predictions.

| Test | Source | Rule | Perplexity before | Perplexity after | NLL saving [interval] |
|---|---|---|---:|---:|---:|
| Coverage | Reuters | Dot | 24.493 | 24.150 | 14.12 [13.17, 15.07] |
| Coverage | Reuters | Radial | 24.384 | 24.029 | 14.66 [13.67, 15.65] |
| Coverage | BillSum | Dot | 23.299 | 22.979 | 13.80 [13.04, 14.58] |
| Coverage | BillSum | Radial | 23.074 | 22.750 | 14.12 [13.32, 14.95] |
| Order | Reuters | Dot | 24.085 | 24.037 | 1.99 [1.50, 2.52] |
| Order | Reuters | Radial | 23.965 | 23.911 | 2.27 [1.70, 2.80] |
| Order | BillSum | Dot | 22.911 | 22.863 | 2.09 [1.55, 2.60] |
| Order | BillSum | Radial | 22.679 | 22.634 | 1.98 [1.40, 2.59] |

The [coverage scores](coverage-scores.csv) and [ordering scores](spacing-scores.csv) include absolute NLL, perplexity, accuracy and log rank. The native rows use the unmodified attention rules. The sharpen and soften controls change every head’s log inverse temperature by +0.02 or −0.02. The [coverage](coverage-effects.csv) and [ordering](spacing-effects.csv) tables include response contrasts. The sharpen_response column is the extra sharpening benefit under the second schedule compared with the first.

## What transferred?

Broader coverage saved 27.8–28.4 millinats on previously examined books and 20.8–21.3 on research abstracts. Alternating saved 3.7–3.8 and 1.9–2.3 respectively. Those are descriptive contrasts conditional on the opened works. The relative ranking of the models changed with source. Under the broader schedule radial scored better than dot by 5.0 millinats on Reuters and 10.0 on BillSum, while dot scored better by 8.8 on books. The 2.6 millinat advantage for dot on abstracts had a seed interval including zero. See the descriptive [coverage](coverage-paired.csv) and [ordering](spacing-paired.csv) comparisons. The primary tests concern training schedules. We do not conclude that either attention rule generally improves pretraining.

## Source integrity and limits

The primary panels contain 256 documents each. We continued the [original intake](../exposure-crossover/) in the fixed training-source order, using the first 151 tokens of news and the middle 151 of bills. We excluded document identifiers, document digests, normalized titles and title families used for training. No selected window contains a 16-token span shared with any of the four fits. Shorter matches, earlier tokenizer exposure and overlap outside these windows remain possible. The eligibility screen may favor less repetitive language. These are held documents from known collections.

* News uses the ApteMod training members of [Reuters-21578, Distribution 1.0](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html), Reuters Ltd. and Carnegie Group. Use is for research. One window per document, 256 groups.
* [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f), Kornilova and Eidelman, uses the training shard. Before model scoring we found that 63 selected bills shared at least a quarter of the smaller document’s five-word set with a training bill. We preserved the panel and grouped related works by connected components at this threshold. That gave 248 groups. Omitting those 63 left 193 works, 191 groups and coverage savings of 13.79 and 14.06 millinats for dot and radial. The ordering comparison remained positive at 2.08 and 1.99.
* The common training data include [ACL and EMNLP abstracts](https://aclanthology.org/). Books and research abstracts are the previously opened evaluation panels described in the [learned-rule study](../learned-rule/). Each contains 256 works. No individual texts or predictions are included.

For each primary comparison we independently sampled paired starts and groups of works with replacement, keeping both schedules and model rules paired. Group multiplicities weight all member documents. We used 100,000 replicates, linear percentile tails 0.025/4 separately for each family, and PCG64 seeds 937223–937225 for coverage and 937227–937229 for order (fit, news, bills). Each positive finding required a lower bound above zero, at least 13 positive seeds and a positive mean following any one group deletion. All four cells passed in each experiment. [Coverage checks](coverage-gate.csv) and [ordering checks](spacing-gate.csv) show all deletion extremes. Other intervals are pointwise, with seed-only resampling on external panels and for the model comparisons. Uncertainty over other choices of training cohorts is outside these estimates.

## What does a coverage advantage mean?

Test all four models on **the same third panel C**. Keep the starting rule, seed, training budget, shared training examples and evaluation weights fixed. The first letter identifies the cohort used in the first three passes, the second the cohort used in pass four. Thus AB means AAAB. Let L be mean negative log likelihood in nats per target.

| History | Last A | Last B |
|---|---:|---:|
| A | AA | AB |
| B | BA | BB |

Define the balanced saving from broader coverage as

    Δ = (AA + BB − AB − BA) / 2
      = [(AA − AB) + (BB − BA)] / 2
      = [(AA − BA) + (BB − AB)] / 2.

A positive Δ means the two broader runs have lower average loss on C. The second line changes only the final cohort in each pair. The third changes only the earlier cohort. Both numbers are identical by algebra, so agreement cannot count as two replications. An average win can hide a loss in one orientation. For example, the table with rows (1, 2) and (1, 4) gives Δ = 1 from final-pass savings of −1 and +3.

## What cancels?

Adding a constant, a history-only term and a last-cohort-only term to the losses leaves Δ unchanged. Indeed Δ vanishes exactly when the table is additive in the two assignments. Encode A by +1 and B by −1 and write the table as

    L(h,f) = c + a h + b f + d h f.

Then Δ = 2d. The interaction survives. The contrast cannot distinguish a mechanism of example diversity from one of order, optimizer adaptation or compatibility of the two cohorts. Three earlier passes and one final pass have different learning rates and exposure counts.

## What travels to another source?

A common mixture of evaluation panels gives the same mixture of their savings. Positive savings on each of two fixed panels therefore imply positive savings on any convex combination of them. A third source can still have an arbitrarily negative saving under the assumption of positive losses alone. These are possible tables, not predictions about a particular training process.

Two conditional guarantees make the missing assumptions explicit.

* If tested sources save at least m, a new source of mixture weight p loses at most b and (1−p)m > pb, the combined saving remains positive.
* If changing the panel changes every cell by at most r, the change in Δ is at most 2r. This is sharp. Compare one table with diagonal 1+r and off-diagonal 1 to another with diagonal 1 and off-diagonal 1+r. Every cell changes by r, and Δ moves from r to −r. A tested saving greater than 2r suffices to preserve its sign under that bound. For tighter reasoning one can subtract common row and column shifts before bounding the residual.

Neither bound can be inferred from a seed interval alone. The formulas concern **loss**, so use log perplexity to compute Δ. Arithmetic averages of raw perplexities have no equivalent guarantee.

## Verification

[Coverage.lean](Coverage.lean) treats losses as real numbers. It verifies algebraic identities and conditional bounds. Data separation, training replay, inference and empirical claims require separate checks. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the Lean path. The [audit](audit.log) lists the axioms of every statement.
