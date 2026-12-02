# E442 · Strict twin success and pairwise fraction

A finite twin has two disjoint exclusive sets \(A\) and \(B\) of positive sizes \(p\) and \(q\). Restrict to their union. The first endpoint requires every \(A\) score to exceed every \(B\) score. The second endpoint requires the reverse. A tie loses at both endpoints. This is the score comparison used by E440. Shared support and other candidates play no role in these comparisons.

## Exact results

- **Strict versus pairwise.** Strict success is equivalent to winning all \(2pq\) directed comparisons, or a pairwise win fraction of 1. A strict failure has pairwise fraction at most \(1-1/(2pq)\). An adjacent swap across the boundary at one endpoint attains this bound for every positive \(p,q\). Thus a single comparison can make strict fail while leaving the pairwise fraction close to one when the exclusive sets are large.
- **Identical score fields.** Each untied pair contributes exactly one directed win across the two endpoints. Each tied pair contributes zero. If \(\tau\) is the fraction of the \(pq\) pairs that tie, the pairwise fraction is exactly \((1-\tau)/2\) and strict success is impossible. This applies when scores are identical for each same candidate across the twin.
- **Independent uniform orders.** The registered model draws the positions occupied by the designated cohort independently and uniformly at both endpoints. Each endpoint has \(\binom{p+q}{p}\) possible position patterns and exactly one successful pattern. The strict probability is \(1/\binom{p+q}{p}^{2}\). A uniform permutation of labeled candidates induces the same position distribution because every pattern admits \(p!q!\) within-cohort labelings. Lean checks the finite slot count and factorial-ratio identity. The Python replay also enumerates actual labeled orders and checks equal fiber sizes.

The earlier `FinQATwinSupport` already proves qualitative impossibility of a successful query-blind strict twin. `FinQATopKCutoff` covers top-\(k\) blockers and examples where complete-support retrieval and strict success move differently. E442 adds the quantitative pairwise fraction relationships, the sharp one-comparison boundary, and the independent position-pattern count. Theorems concern finite per-twin scores and a stipulated random law. They do not estimate native performance, uncertainty across source groups, or model causal effects. Pairwise outcomes within one learned ranking may be dependent.

## Replay

The package uses Lean 4.23.0 and built Mathlib v4.23.0 at revision `37df177aaa770670452312393d4e84aaad56e7b6`.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean
```

The replay checks file digests, compiles with warnings as errors, audits all 23 public theorems, and independently replays 670,761 ordered pairs of synthetic score fields, 64 adjacent-swap arity shapes, and 53,193 labeled permutations over 25 arity shapes. It needs Python 3 and the locally built Lean dependencies. It uses generated inputs only.
