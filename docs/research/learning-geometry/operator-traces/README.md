# A trace survives removal, but its direction changes with the training text

Two attention models start with the same predictions. For 256 updates we give one model a spline and the other an equally sized linear branch. Then we turn both branches off and train for a further 256 updates. How much of the difference survives in the remaining weights?

**Most of the difference along the original direction persists.** For each training mixture, call the spline-minus-linear difference at the switch one unit. By the end, the projection in that direction ranged from 0.927 to 1.049 units across six runs, averaging 0.971. The models also changed in other directions. Between 28% and 35% of the final squared difference lies outside the two-dimensional picture below.

![Checkpoint paths above and hidden squared length below](operator.png)

The apparent similarity of the three top panels is partly by construction. We choose a new pair of axes at the switch in each start. The two arrows at that step have no hidden component. Compare the later points with their own switch markers. Some look almost stationary while the lower panel shows substantial movement outside the view.

**Across training mixtures, we found no common direction.** The full-vector cosine between the Reuters and BillSum differences was 0.012, 0.005 and −0.006 at the endpoint. Within one mixture the cosine between the switch and final difference averaged 0.828. There are just three paired starts. When we tried all 36 within-layer head permutations, the original matching ranked 8th, 22nd and 29th by endpoint cosine. Those ranks describe a control, not a statistical test.

A persistent score difference can be useful, harmful or irrelevant. It can also arise from ordinary path dependence in training. These measurements alone do not establish a predictive benefit, the presence of a dedicated circuit, or a distinction unique to splines.

## Reading the geometry

Imagine a query comparing two earlier words. If we add the same bias to both keys, both dot products shift equally. The gap between the scores stays fixed. A second ambiguity appears if a query coordinate doubles and its matching key coordinate halves. Even the original dot products stay fixed. Watching individual parameters can therefore suggest motion that has no effect on attention.

Instead, we measured the matrix that determines every score difference for a fixed normalized input. Let x and v be centered, normalized residual vectors before LayerNorm’s learned gain and offset. In one head write the query as Qx + b and a key as Kv + c, folding the learned LayerNorm affine map into Q, K and the biases. With two possible keys the score gap is

    (Qx + b)ᵀ K(v₁ − v₂) / √32.

Stack the bias as a final column of Q. The resulting matrix B = [Q b]ᵀ K / √32 has 97 rows and 96 columns. We remove the mean coefficient along each centered input axis, since a constant coefficient contributes zero on that subspace. A direct check uses actual hidden vectors from two training windows. The represented gaps reproduce the masked attention probabilities. [Finite-sum proofs](Operator.lean) · [Axiom audit](Operator.log).

For each training mixture take B from the spline-trained decoder minus B from the linear-trained decoder. Keep head order fixed and stack both layers and all six heads. The resulting 55,872 entries describe a change in the scoring rule. The auxiliary branches are disabled for every measurement, including checkpoints at which the model still used them during training. This retains temperature changes and depends on the hidden coordinate basis. An input representation may itself have changed. A difference here need not cause a change in token accuracy.

### A fixed plane with a visible error check

For each start, normalize the two difference vectors measured at the switch. Call them u and v. The sum u + v is perpendicular to the difference u − v because the two squared lengths are equal. We normalize those axes, then project earlier and later differences onto the same axes. We divide screen coordinates by the root mean square of the two lengths at the switch. Each start has its own plane.

The missing fraction is one minus the squared projected length divided by the squared full length. At initialization the difference is zero, so this fraction and its angle are undefined. At the switch both vectors lie in the plane by construction. The cosine between the two mixtures always uses the full vectors. The comparison with all 36 within-layer head permutations is descriptive. Heads share an initialization and are not exchangeable random samples.

### What can the picture hide?

Write two full unit vectors as a + x and b + y, where a and b are in the displayed plane and x and y are perpendicular to it. Their full cosine equals a·b + x·y. The absolute error from using the displayed dot product is at most the product of the missing lengths. With 9% and 16% of squared length hidden, that bound is 0.3 × 0.4 = 0.12. If one vector is the switch vector, its missing length is zero, so the dot product with it is exact. This uses the original full lengths for normalization. Rescaling both visible arrows to unit length would change the comparison.

[Projection proofs](Projection.lean) · [Axiom audit](Projection.log). The four results establish perpendicular axes, preservation against a fixed in-plane vector, a finite Cauchy–Schwarz bound and the resulting projection error bound. They concern the mathematical representation. The numerical checks test the actual fitted matrices.

[Differences over time](trace.csv) · [Between mixtures](cross.csv) · [Coordinates](plane.json) · [Checks](checks.log). To reproduce the figure and verify the projected quantities, use Python with NumPy and Matplotlib and run <code>python replay_geometry.py</code> in this directory. The separate score reconstruction used 48 full checkpoints and checked 288 head instances on two common training windows. Replaying the aggregate data verifies the projection, while reproducing training requires the original tapes and checkpoints.
