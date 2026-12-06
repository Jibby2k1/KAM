# Does ranking-invariant score fitting help distant retrieval?

At rank eight, centering legal candidates by the query-row mean improved how closely the approximation followed score differences. The top-eight address gains were small and correct-token recovery remained unresolved. This reuses the opened geometry test hosts as a mechanism diagnostic. Only the validation hosts were used to fit the maps.

| Width | Centered error reduced vs raw-moment fit | Original slots retained, raw → centered | Paired slot gain | Paired eligible recovery gain |
|---|---:|---:|---:|---:|
| 192 | 3.72% [0.28, 6.69] | 53.93% → 54.55% | +0.62 [0.07, 1.15] pp | +0.16 [−0.44, 0.79] pp |
| 288 | 5.64% [2.78, 8.47] | 53.56% → 54.55% | +0.99 [0.50, 1.51] pp | +0.18 [−0.50, 0.91] pp |

The intervals pair 64 hosts and three seeds, with 8,192 queries and 3,386 eligible distant lexical misses per seed. Neither width clears the registered five-point slot and two-point recovery criteria. No moment eigenvalues hit the relative floor at these final correct-label checkpoints.

If every score in a row increases by the same amount, pairwise comparisons and ties are preserved. Thus a vector of score errors splits into its common offset and the part that can change rankings. For PCA, **97.49% and 97.62%** of squared error was in the common offset. For the raw-moment fit the percentages were **20.30% and 20.43%**. The centered fit actually has 8.54× and 7.68× the raw squared error of the raw-moment fit, while it has smaller centered error. Raw error alone would choose the opposite ranking of the fits.

Among the 3,386 eligible targets per seed, 672 had one legal occurrence and 2,714 had multiple occurrences. The raw-moment fit recovers roughly 3% of single-occurrence targets and 27% of repeated targets. Centering does not improve the single-occurrence point estimate at either width. This difference helps explain why recovering a specific address and retrieving the correct token are different tasks. Multiplicity is an analysis label that uses the true target and was unavailable to the selector. The aggregate also reports fixed exact boundary-gap bins. Neither multiplicity nor gap alone identifies a causal explanation for the full recovery difference.

The [Lean proof](RowScoreGeometry.lean) establishes order preservation, tie preservation and the squared-error identity over real scores. Lean 4.23 with Mathlib used only standard axioms in the [audit](RowScoreGeometry.audit). The CPU replay uses exact tie calls and FP64 score arithmetic from BF16 checkpoint features.

- [Frozen protocol](PROTOCOL.md)
- [Aggregate results by age, control, gap, and multiplicity](summary.json)
