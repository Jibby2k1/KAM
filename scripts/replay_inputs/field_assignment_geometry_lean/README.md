# Exact Cartesian field assignment and ridge completion

For a finite Cartesian bank, the score \(u(r)+v(c)\) has a partition function equal to the product of the row and column partitions. Lean checks the resulting log-loss decomposition and its two-symbol specialization. The single-field terms are \(\log(1+e^{-m})\), with derivative \(-e^{-m}/(1+e^{-m})\). The reduced objective averages the complete training banks on an unordered fit graph. Rescaling by the number of training banks gives the positive effective ridge coefficient used here. Lean checks the diagonal and off-diagonal slice derivatives and the first-order equations at coordinate minima. For the loop-free fit graph of E645, these are precisely the one-coordinate slices of the reduced objective up to constants.

At any such stationary point each exposed query identity has a positive matching diagonal. Its weight on another identity is negative if that pair occurred in fitting and zero otherwise. An unexposed query identity has a zero row. Thus an exposed query in each of two fields gives a unique winning cell whenever the correct cell is present. Every competitor differing in at least one field has lower score. This conclusion also applies to a sparse **scoring** bank because the strict inequality is pointwise. The Cartesian condition belongs to the **training** factorization. A query with an unexposed symbol can still beat the transposed rival while tying a one-field distractor, so strict whole-bank retrieval adds a real check to reciprocal direction alone.

Changing both cross weights for a held pair while fixing the rest of the matrix leaves every ordered fit logit unchanged on every other two-symbol fit bank. Setting the two weights above both matching diagonals makes the transpose the unique winner on that held two-symbol bank, for either orientation by symmetry. The checked connected four-cycle realizes a stationary solution at the exact \(\log 2\) scale and an all-fit-logit-preserving held reversal. The source separates exact stationary completion from identification by fit-score observations. Changing the unobserved coordinates can change the ridge penalty. The argument uses prescribed field features, finite additive scores and a positive ridge. It does not assert numerical optimizer convergence, natural-language parsing, or empirical representation quality. General minimizer existence and strong convexity are separate standard analysis, and the Lean file uses explicit coordinate minima or stationarity along with one exact stationary witness.

The product partition itself is elementary and existing RCI models train with row and column factors. The matched field-swap and finite ridge completion are the useful diagnostic scope. The fit-null pair perturbation specializes the KAM E493 training-null mechanism to observed whole-bank logits. E394 and E524 test different learned representations and exposure geometry. [RCI](https://aclanthology.org/2021.naacl-main.96/)

## Verification

Use built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0 and Python 3.10 or later.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

The replay builds with warnings treated as errors, checks the axiom list for all 19 public theorems, and regenerates the independent exact fixture. The fixture uses rational probabilities and integer multiples of exact logarithmic units. It checks 51,984 Cartesian candidate probabilities, 2,012 stationarity coordinates across 90 small exact graphs, and 168 distinct held pair reversals with every fit logit unchanged. It also tests sparse training failure of the product formula and the reciprocal-only tie effect.

E645 is the generated experimental prospect. Its stage SHA-256 is `0e934e701004c35b3aabf73d85619c1e2526c996ae082eb797553a68c342b0a4` and its independent generated receipt SHA-256 is `f74e1444a554c82abf45ca793d1001a6745f56011c9ec2d1fec9771c768abf3f`. This E646 package uses no private or native input.
