# More information in hindsight can mean worse predictions

Our [local formatting model](../local-formatting/) remembers whether the current space is the first in a run. What happens if it remembers the exact length so far, up to eight? On BillSum the finer distinctions explained **more than twice as much** of the observed pattern as on Mathlib. But learning all those distinctions within 150 predictions cost more than they saved.

![Hindsight information and extra regret on two sources](memory.png)

Each row adds one detail to the predictor. “Previous run” adds a flag for whether the previous run contained multiple spaces. “Previous run + duration” adds that flag to an already duration-aware model. All models start over at each window, using a half-count for each binary outcome in every context. A run that starts before the window is treated as new, and an unfinished run has no final exit observation.

## Two ways to score the same memory

Imagine two contexts, each observed once. One produced a repeat and one an exit. After seeing both, separate probabilities of one and zero fit perfectly. A pooled hindsight forecast of ½ loses two bits. At prediction time, the split model had no previous examples of either context. It predicted ½ twice and also lost two bits. The pooled online model predicted ½ then ¼ for the observed outcomes and lost three bits. The split saved one bit online, even though it explained two in hindsight.

For each window, fit the best constant repeat probability separately in each context using the full window. Call the resulting loss B. Call the loss incurred predicting each token before seeing it L. The difference R = L − B measures regret against that hindsight fit. Comparing a coarse and a fine memory gives

    online saving = (B_coarse − B_fine) − (R_fine − R_coarse).

The first difference is empirical conditional mutual information, weighted by the fraction of positions where the decision occurs. It can be positive even for meaningless distinctions on small samples. The second difference measures the additional gap to hindsight. Neither term estimates the amount of information in the population.

| Extra duration detail | Hindsight gain | Extra regret | Net saving [adjusted 95% interval] |
|---|---:|---:|---:|
| Mathlib | 12.11 | 7.98 | +4.13 [3.37, 4.81] |
| BillSum | 29.89 | 43.17 | −13.28 [−15.88, −10.57] |

Units are millinats per token over all targets. Even the positive result fell short of the specified five-millinat threshold. The decomposition is explanatory and was added after the online test.

[Lean proof](Memory.lean) · [Axiom audit](Memory.log). For binary empirical frequencies the proof bounds log loss, proves the best-fit inequality and shows that splitting a group cannot increase the fitted loss when the pooled frequency is interior. A pure group has zero entropy and all positive-weight subgroups are pure. The final lemma checks the online decision criterion. The empirical calculations and permutation tests are separate.

## Does order carry useful information?

For 384 Mathlib and 512 BillSum windows we shuffled interior run lengths 999 times per window, preserving the first and last runs. All coarse and duration-only likelihoods stayed constant. This is expected because within each context the half-count predictor assigns the same total probability to every ordering of a fixed number of repeats and exits.

Remembering the previous run hurt all four direct comparisons. Actual order showed no reliable advantage over randomized order for either previous-run model on either source (one-sided permutation p from 0.572 to 0.772). This tests one specific memory of order. It leaves richer histories open.

This is a follow-up on previously examined panels. No neural weights changed. We compared binary continuation losses, which add directly to full log loss when all other conditional probabilities stay fixed. We verified left-to-right scoring on every original window and one shuffle per window, independently recomputed the ten intervals and checked the decomposition per window. We used 50,000 bootstrap samples of 25 areas for Mathlib or 512 windows for BillSum with Bonferroni adjustment across ten comparisons, conditional on the simulated shuffles.

[Contrasts](decisions.csv) · [Information terms](information.csv) · [Losses](costs.csv) · [Plot script](plot.py). CSV values use nats. H is first versus later, D is duration, P and Q add previous-run status to H and D respectively. D-H denotes H loss minus D loss.
