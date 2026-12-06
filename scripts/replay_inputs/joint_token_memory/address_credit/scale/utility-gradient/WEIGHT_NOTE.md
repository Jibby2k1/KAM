# Why weight shuffling can change gradient strength

A row with unweighted score gradient (g_i) gets gradient (w_i g_i) under detached utility weighting. The full score gradient is the concatenation of the rows, so its squared norm is (sum_i w_i^2lVert g_iVert^2). The division by the common number of eligible rows scales both sides equally.

If a uniform shuffle assigns the same weights to different rows, each row gets, in expectation, the mean of the squared weights. The expected squared norm becomes (overline{w^2}sum_ilVert g_iVert^2). The difference from the utility assignment is

[
sum_i(w_i^2-overline{w^2})(lVert g_iVert^2-overline{lVert gVert^2}).
]

For two rows with gradient lengths 1 and 2 and weights (1/2) and (3/2), assigning the larger weight to the larger gradient gives squared norm (9.25). Crossing the assignments gives (3.25). The uniform shuffle average is (6.25). Both assignments use the same weights and their sum is two. What changes is their alignment with the gradient lengths.

The [Lean file](WeightAssignment.lean) checks the finite-sum factorization and centered difference. Uniformity is an assumption about the shuffle law. The implementation uses deterministic pseudorandom rank keys and stable ties. An individual shuffled batch need not attain the expectation. Norm matching removes the overall conditional score magnitude difference in each batch. Since a learned Jacobian maps these score gradients back to parameters, these controls do not determine parameter-gradient or Adam-update norms.
