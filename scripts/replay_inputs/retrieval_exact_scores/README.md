# E421 · Exact scores identify the first bridge dose

This is a post hoc richer-observation diagnostic on frozen generated E420. It keeps the same five paired source seeds, two teacher gauges, 1,152 training pairs per fit and fixed held panels. The E421 solver receives exact training pair margins. The E420 logistic learners received only the signs. The conditions differ in supervision and solver, and the original cross-type comparisons provide context for the identification result.

| Cross-type pairs per query | Exact training design rank | Exact-score held within-type pairs | Exact-score held cross-type pairs | E420 sign-only rank-three cross-type accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 72 of 144 | 5,760 / 5,760 exact | 5,760 / 5,760 ties for zero-filled completion | 50.00% |
| 1 | 144 of 144 | 5,760 / 5,760 exact | 5,760 / 5,760 exact | 85.90% |

Both orders are replayed for each pair. At dose 1 the reconstruction has zero integer error for every held margin and gets 960/960 complete query-gauge trials per role. At the same dose the E420 sign-only rank-three learner got 54.69% complete cross-type queries and the full-width sign-only companion got 78.06% of cross-type pairs and 26.04% complete queries. The sets of trials condition on the same five generated codebooks and two related gauge worlds.

For each of the 20 fitted cells an FP64 least-squares solver proposes coefficients, rounded to integers before strict admission. The admission requires every exact integer training equation, an independently checked nonzero pivot minor modulo prime 65,537, and a structural upper bound matching its rank. All 23,040 integer equations pass. The modular result certifies rank over the reals because a square integer minor with a nonzero residue has a nonzero integer determinant. At dose 1 this proves uniqueness among unrestricted real score matrices. It independently recovers both rank-three teacher matrices exactly. The recovery stage seals hashes of the candidates before constructing any held feature/margin panel.

At dose 0 the diagonal restriction is unique and the 72 off-diagonal coefficients are free. Setting them to zero gives the minimum-Frobenius unrestricted solution, of rank six here. Its exact cross ties are a property of that choice. Both independently recovered rank-three teachers also fit every dose-zero margin exactly, yet reverse each of the 2,880 distinct cross-type pairs between worlds. A policy with the same observed information in both equally weighted worlds has at most 50% unconditional cross accuracy. This distinguishes exact ambiguity from the behavior of the zero-filled completion and the small unsupported numerical margins of the sign-only solver.

## Reproduce

Use Python 3.11 and NumPy 2.4.6 as in the reference run.

    ./check.sh python3

The archive bundles exact copies of the minimal E420 source and aggregate receipts under `source-parent`. It contains no fitted checkpoints, coefficient arrays, native records, or individual held rows. The replay regenerates the E421 fit seal and held aggregate byte for byte, and repeats 96 independent Fraction-solved systems and five invalid-case checks. Integer bounds are checked before unscaled products, and metric correctness uses the original strict `1e−9` cutoff in integer units. No GPU or network is used.
