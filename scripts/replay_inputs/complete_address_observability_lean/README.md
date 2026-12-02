# E379 · Complete-family address observability

Let a frozen observable tuple be the only input available to one deterministic decoder, and record one required address for each view of each family. A whole family succeeds when all its views receive their required addresses.

A family is internally consistent exactly when no observation in it demands two different addresses. An internally consistent family therefore specifies a partial map from observations to addresses. A set of families can be solved simultaneously exactly when each is internally consistent and each pair agrees on the intersection of its observed features. The proof constructs a decoder by returning the unique demanded address on the union of the observed domains and an explicit default elsewhere.

The maximum complete-family count equals the size of a largest independent set of internally consistent families, with an edge for a shared observation that demands different addresses. For nonnegative family weights, the corresponding exact maximum is the maximum-weight independent set. The weight hypothesis matters. If two families force the same output and have weights +1 and −2, the positive family alone is compatible, yet a decoder can score at most zero because it cannot solve just one twin.

If each family's fixed class is a function of each of its observable inputs, independent per-class decoders can be stitched into one decoder. In that setting all per-class optimal nonnegative weights can be attained simultaneously. A visible family identifier is a special case, so only internal consistency remains. The guarantee uses the stated observable class key.

The exact perfect-row count on the same complete carrier is equivalent to perfect family accuracy. Every failed family contains a missed row of its own. For equal positive family width k, the failed-family fraction is therefore bounded by k times the row error fraction. At large width the two metrics can still diverge sharply. One formal witness has internally consistent families and **99,901 of 100,000** correct rows while the optimum solves only **1 of 100** complete families. Another puts one contradictory row into every family. It attains **999 of 1,000** correct rows per family with zero complete success. A generated independent fixture also gives a strict preference reversal, where the unique row-optimal choice solves one family while a different choice solves two.

These are exact existence and capacity statements for a declared observable tuple and arbitrary deterministic decoders. The constructed lookup has the labeled panel demands available. Empirical architecture performance and the accuracy of learning that map from finite examples are separate.

## Replay

Use a built Mathlib v4.23.0 checkout at commit 37df177aaa770670452312393d4e84aaad56e7b6, Lean 4.23.0, and Python 3.9 or later.

    ./check.sh /path/to/mathlib /path/to/lean /path/to/python3

The replay authenticates sources, compiles 35 named theorems with warnings treated as errors, and audits their standard axioms. A separate exhaustive Python oracle checks 4,096 ordered three-family panels, including 16,444 admissible subsets, plus rational-weight and visible-class optima. The generated fixture examines row and family counts, including empty and unequal view sets, without loading any model, dataset, holdout or external assets.
