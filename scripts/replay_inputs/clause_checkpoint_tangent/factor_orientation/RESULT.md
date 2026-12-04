# The features turn toward the teacher and gain relative weight

The earlier checkpoint comparison found a **+6.453** gain in teacher enrichment from the learned readout basis at 512 labels. Across the same 12 pairs, **+4.112** of that total is associated with feature orientation and **+2.341** with relative factor norms. Both terms are positive in every fit. Orientation is the larger term in 11 of 12 fits. Its **63.7%** pooled share falls below the prospect's two-thirds cutoff for descriptive dominance. [Earlier trajectory](../RESULT.md) · [Prospect](PROSPECT.md) · [Safe receipt](angle-mass.safe.json)

| Relative factor-pair norms | Frozen orientation | Learned orientation |
| --- | ---: | ---: |
| Frozen | 1.049 | 4.110 |
| Learned | 2.339 | 7.501 |

Each factor slot has a squared length \(s_j=\|\ell_j\|^2\|r_j\|^2\) and a squared directional alignment \(a_j\) with the teacher. The readout's teacher enrichment is \(16\sum_j s_j a_j/\sum_j s_j\). This is a weighted average of angular alignments, scaled so an isotropic response gives one. Borrowing only the angles or only the norms from the other checkpoint gives the two off-diagonal cells. The reported orientation and relative-norm contributions average both possible substitution orders and sum to the observed diagonal change.

With equal weights on all 30 slots, learned orientation still adds **+3.771** enrichment. The four cells have a positive interaction of **+2.101**, showing that changes in norms tend to increase the importance of slots whose teacher alignment improves. Rescaling the two factors reciprocally within a slot preserves both the magnitude and angular terms. The comparison uses corresponding slots under the shared initialization. Mixing slots across coordinate systems can change the decomposition.

The full earlier readout endpoints, traces and spectra reproduce exactly in all 12 fits. The independent archived replays produce the same aggregate SHA-256 **4b7e49ef179537fb206fa00fb046b0cdad14071b8958e16a580f2c9e68593467**. All six generated tests pass, including orientation-only and norm-only changes, common permutations, reciprocal rescaling and a zero-mass stop. The study concerns stored checkpoint coordinates. Determining whether the measured change drove the accuracy trajectory calls for an intervention during training.
