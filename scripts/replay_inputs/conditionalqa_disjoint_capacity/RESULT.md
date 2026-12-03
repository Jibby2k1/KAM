# Approximate search with exact partial-capacity verification

The fixed follow-up tries three disjoint covers of the 401 original ConditionalQA twins for a lower bound. It sums exact certified failure counts only within a cover and takes the largest across covers. The cover results do not improve the inherited global lower bounds. The constructive side instead optimizes a smooth grouped surrogate over one shared residual, rounds it once, and checks the norm and every original comparison exactly. All target-conditioned results concern the same fixed feature coordinates.

| Norm cap | Sign-only error interval | Raw margin 0.10 error interval |
| ---: | ---: | ---: |
| 0.50 | [16, 320] | [363, 401] |
| 1.265 | [5, 272] | [80, 400] |
| 2.00 | [2, 245] | [54, 399] |

At the original operating cap, there is a residual with 129 of the 401 pairs strictly correct, compared with the best frozen E495 count of 32. This is a labelled existence witness on that assessment, with no role in choosing a train-only solution. The sign-only optimum may be substantially better than the witness. The direct certificate at floor 0.10 is also loose at this cap. [Exact reported brackets](receipts/disjoint-error-brackets.safe.json) · [Arithmetic verification](verify_e621.py) · [Immutable source](E621_SOURCE_V1.tar.gz)
