# Can the model match two endings to two passages?

[Try the assignment](https://www.raulv.dev/KAM/assignment.html) · [The frequency experiment](../frequency.md) · [Late calibration](../calibration/)

Give a model two passages ending in the same token, then show it the two observed next tokens. Which one belongs to which passage? A general preference for a common word helps both possible assignments equally. The choice tests something more specific than ordinary next-token performance.

![Ordinary loss improved while paired matching effects remain unresolved](assignment.svg)

## A worked example

Suppose the model gives the first passage probabilities .6 for A and .2 for B, and the second .1 for A and .4 for B. The other vocabulary items take the remaining mass. If A then B is the factual order, the product is .24. In the other order it is .02. The probability of the factual assignment among these two orders is .24/(.24+.02), or about 92.3%.

Doubling the weight on B multiplies both products by two before normalization. Each order also receives the same two normalization factors. The final choice is unchanged. For scores $s$ the log odds are

$$m=s(i,a)+s(j,b)-s(i,b)-s(j,a).$$

The factual probability is $1/(1+e^{-m})$. If the final score is an affine readout, the margin is the dot product of the difference between hidden vectors and the difference between the two vocabulary rows. Any adjustment depending only on the last visible token and the candidate cancels when the last visible token is shared. [Nine formal identities](Pair.lean)

## What happened after training?

We used the same two readers, two initializations and six starts at update 216. We paired disjoint Web hosts or publication days within each site, matched prefixes sharing the last token and kept ties. Matches exclude the initial anchor-only prediction. Each position entered at most one pair in a given comparison. There were 2,345 Web and 2,843 technical matches from 404 contributing group pairs. A separate same-position comparison retained only 484, so those results are descriptive.

| Change from starting with training frequencies | Bits saved per assignment | Accuracy change, percentage points |
|---|---:|---:|
| Web, dot | +.00298 [−.00256, .00869] | −.07 [−1.40, 1.26] |
| Web, projected hinge | +.00295 [−.00260, .00867] | −.23 [−1.56, 1.12] |
| Four sites, dot | +.00520 [−.00036, .01091] | +.82 [−.25, 1.89] |
| Four sites, projected hinge | +.00524 [−.00031, .01096] | +.81 [−.28, 1.86] |

**All eight intervals include zero.** The ordinary prediction benefit does not establish better discrimination between the two orders. The comparison cannot exclude a small benefit and does not isolate long-range evidence. Position, subject and spelling can all change a score. Equal-token ties get one bit of loss and half a hit.

Each host or day was assigned to just one partner from a fixed permutation of sorted group IDs within the site. Within each pair of groups the matches use original window and position order for each last token, up to the shorter list length. The stricter rule also keys on position. For the primary results we averaged starts then resampled whole contributing group pairs with replacement 30,000 times within each panel, combining the four sites equally. Two-sided tails .025/8, minimum effect .002 bit per pair or .002 accuracy, consistent sign in five starts and after each contributing group-pair deletion. These intervals condition on the particular matching. An independent implementation replicated coverage, scores and all decisions.

## How is this related to information?

Imagine a fair coin $B$ randomly ordering the two candidates for display. Let $X$ contain the passages and displayed candidates. A probabilistic decoder $q$ attempts to recover the coin. In the population, the log score in bits satisfies

$$1-L(q)=I(B;X)-\\mathbb E_X D_{\\rm KL}(p(B|X)\\Vert q(B|X)).$$

The left side is the expected gain over guessing. A better decoder can increase that gain while leaving the information in the displayed problem unchanged. A difference in observed scores is not an estimate of the change in true mutual information. The Lean identities cover the assignment algebra and ties. This population identity and the empirical uncertainty are separate.

[Coverage](coverage.csv) · [All scores](scores.csv) · [Family means](families.csv) · [Effects](contrasts.csv) · [Lean checker](proof.sh) for Lean 4.23.0 with Mathlib v4.23.0
