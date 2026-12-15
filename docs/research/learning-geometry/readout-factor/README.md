# The correction followed the starting model

Changing the order of the training examples left a strong resemblance between the learned query weights. Changing the initial backbone almost erased it. **The same learned correction that helped on familiar text hurt on Kubernetes.** Borrowing weights from a different start appeared to fix the problem. Simply turning the correction off also worked.

![Weight components through training and gains over zero after a transplant](readout-factor.png)

The two right panels hold the new training order fixed. Green dots clear the decision rule for better prediction than zero correction, orange dots for worse. Gray means unresolved. The left panel measures the weights before any transfer.

## The control that changed the interpretation

Take the uncentered random recipient on Kubernetes. Positive savings mean lower loss, in millinats per target.

| Intervention | Saving | Adjusted interval |
|---|---:|---:|
| Turn off its correction versus leaving it intact | 4.317 | 2.451 to 6.160 |
| Borrow from a new backbone versus intact, averaged across orders | 4.439 | 2.158 to 6.767 |
| Borrow versus off, original order | 0.011 | −1.203 to 1.182 |
| Borrow versus off, reshuffled | 0.232 | −0.889 to 1.366 |

The last two comparisons ask what the borrowed weights themselves contribute. Neither clears zero. The same qualitative pattern held in all four Kubernetes variants. Removing the original correction accounts for most of the apparent gain at the point estimates. The data cannot establish that borrowing and removal are equivalent. Even 4.317 millinats corresponds to only about 0.43% in perplexity.

## What repeated across fits?

The weight agreement score rose from 0.637 after one update to 0.967 after 32 and ended at 0.862 when the starting backbone was shared but order changed. Sharing only the order gave −0.016 at the end. Sharing neither gave −0.017. These are descriptive comparisons in the trained parameter coordinates.

- On Reuters and BillSum, changing the starting backbone increased loss in all eight variants under both orders. Changing order alone increased loss in six of eight with a shared backbone and zero of eight with a different one. No consistent order penalty passed both slices.
- After reshuffling, the same-start donor beat zero in six of eight familiar comparisons and lost in all eight external comparisons. A different backbone never reliably beat zero in either order on any sample. Neither order produced a reliable advantage over its sign reversal for those different-backbone donors.
- On Kubernetes, all four different-backbone transfers beat the corresponding same-start donors under both orders. On Europe PMC those differences remained unresolved. The intact correction hurt in three of four Europe PMC comparisons.
- The average of the two sign losses fell below the zero loss in 19,719 of 441,600 start-window comparisons, yet in zero of 1,280 start-panel means. These repeated measurements overlap. A convexity assumption at the window level would have been unsafe.

The earlier [coordinate spline experiment](../query-splines/) tested curves on individual inputs. This one tests **projected absolute-value features**, a different kind of piecewise linear query. It gives no general advantage over dot attention. The [local training comparison](../local-training/) and [expert choice study](../expert-choice/) ask separate questions about how to train and combine parts.

## What did we borrow?

A query is how a token asks earlier tokens for information. Take two query coordinates at a time. Project the pair onto two lines, take absolute values, optionally subtract the starting feature means, then mix the two results back into the query using a small matrix W. A bend can sense combinations of inputs that two separate curves miss. For instance, |x+y| exceeds |x−y| precisely when xy is positive, since the difference of the squares is 4xy. [Why that matters for binding](../spline-binding/)

We froze a trained recipient. Only W moved, in both blocks together. The vocabulary predictor and all the recipient’s other parameters stayed in place. We [paired the two columns by line direction](../readout-matching/) before moving them. A donor always began with the opposite arrangement of lines, diagonal versus random perpendicular. O and P name random and diagonal recipients respectively. N leaves features uncentered and C subtracts a fixed reference.

| Predictor | Starting backbone | Training order |
|---|---|---|
| X | Recipient’s intact model | Original |
| Z | Same model with W set to zero | Original |
| Aa | Same initial backbone | Original |
| Ab | Same initial backbone | Reshuffled |
| Ba | Different initial backbone | Original |
| Bb | Different initial backbone | Reshuffled |

We fixed the donor’s initial feature directions across its four training runs. We held the reference batch fixed when changing order. In centered fits, changing the starting backbone can also change what the reference batch produces. All fits ran 512 updates. A different backbone can change the meaning of the coordinates themselves, so failure to transfer raw weights leaves open the possibility of a shared computation expressed in different coordinates.

## A sign test and a zero test

Suppose loss is 10 with a borrowed correction, 12 with its sign reversed and 9 when switched off. The original sign wins by two, yet using the correction costs one. Write L+, L− and L₀ for these losses. The sign-sensitive gain is (L− − L+)/2 = 1. The average cost of both signs relative to zero is (L− + L+)/2 − L₀ = 2. Subtracting gives the actual saving of −1. This identity holds for any finite losses. It requires no local approximation.

## How the weights change

For one weight, call the values from Aa, Ab, Ba and Bb respectively a, b, c and d. Calculate four averages using the signs ++++, ++−−, +−+− and +−−+. These capture a common component, the backbone contrast, the order contrast and their interaction. Their squares add to (a²+b²+c²+d²)/4. Sum over coordinates, seed blocks, variants and layers before converting to shares at each step. Step zero has zero weights and no defined shares. The common component can include agreement by chance with only four fits. These shares describe weights in their original coordinate slots, before matching. They do not measure how much each component helps prediction.

[Sign proof](SignEffect.lean) · [Audit](SignEffect.log) · [Sum of squares proof](Cross.lean) · [Audit](Cross.log). Lean 4.23.0 checked six algebraic statements with warnings treated as errors. The empirical comparisons remain separate.

## How to read the evidence

All four samples had been examined previously. Each window contributes 150 targets. We resampled 16 paired starts and groups independently in 100,000 bootstrap draws per panel. Europe PMC had 256 windows in six journals, Kubernetes 100 in 82 groups, Reuters and BillSum 512 each with individual windows as units. Inference is conditional on this training data. Few journals and extreme percentiles limit precision.

Each of 320 comparisons required a two-sided percentile interval excluding zero with tail probability 0.025/320 and agreement across at least 13 starts. A consistent backbone or order penalty had to pass at both levels of the other factor. A different-backbone donor had to beat zero and its own sign reversal under both orders, then beat X on average to qualify as a correction. A broad claim required all eight comparisons across a pair of domains.

[Mean scores](means.csv) · [Paired tests](gates.csv) · [Sign breakdown](sign.csv) · [Weight trajectories](trajectory.csv) · [Chart script](plot.py)

Positive A−B favors B. The prefix neg flips both columns and rev reverses the pairing. The interaction is (Bb−Ab)−(Ba−Aa). The different-X row compares the average loss of Ba and Bb with X. The sign table counts negative average costs across starts and across individual start-window pairs.

## How much do the weights agree?

Four equally strong, mutually orthogonal vectors already give a 25% common share. To see how much agreement persists, compare two pairs of training runs at a time. For a shared backbone, take twice the sum of the Aa·Ab and Ba·Bb inner products, divided by the sum of all four squared norms. Equivalently, double the common plus backbone share and subtract one. Repeat for shared order and for neither factor shared. A score of one means identical weights, zero means zero net inner product, and minus one means exact negatives. The score pools coordinates before division and can hide cancellation. We checked the two computations against each other. [Descriptive agreement](similarity.csv)

All 25 L4 jobs completed in 1,402 allocated GPU seconds. We checked 32 result files covering 320 training paths including 64 exact duplicate replays within this design. The original trajectories, optimizer states, and intact and paired scores reproduced. A second calculation verified all 240 score rows, 80 sign summaries and 320 paired tests.
