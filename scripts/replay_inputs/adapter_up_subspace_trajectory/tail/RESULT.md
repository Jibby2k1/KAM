# How much of the adapter’s write can the matched query map miss?

For the three matched linear–SiLU checkpoint pairs at block 16 and update 256, the largest orthogonal loss for an arbitrary unit in-span direction is **0.191–0.228**. The measured principal angles give a minimum **94.7%** retained squared norm under projection into the paired span. When the comparison accounts for the up matrix's actual singular values, the largest out-of-span operator norm is **0.0264–0.0275** of the original operator norm, taking the larger direction of each pair. The conditioned result shows that the largest orientations available in theory contribute little at the scale of the trained up map. It bounds relative operator norms. The fraction of any individual small write that falls outside the paired span can still be larger. [Worst-angle replay and exact bound](NOTE.md)

| Block-16 comparison | Fixed pairs | Worst direction | Weighted up-map loss |
| --- | ---: | ---: | ---: |
| Linear and SiLU, matched seed and update 256 | 3 | 0.191–0.228 | 0.026–0.027 |
| Updates 64 and 256, same fit and map | 6 | 0.935–0.948 | 0.422–0.446 |
| Independent seeds, same map and update 256 | 6 | 0.999976–1.000000 | 0.433–0.455 |

![Worst directional displacement and amplitude-weighted loss across four decoder blocks](../../../../docs/demo/media/adapter-up-subspace-tail.png)

For an up map W and the other checkpoint’s projector Q, the weighted comparison is ‖(I−Q)W‖₂/‖W‖₂. Its numerator bounds the unmatched output for a unit inner input, in the archived model coordinates. The study evaluates both directions of each pair. Both the training-age and seed comparisons show much larger operator movement than the query-map comparison. In the three block-16 matched pairs, the four worst axes carry **15.4–17.4%** of the total squared projection loss. High mean affinity alone would allow a single much worse angle. [Checked sharp bound](formal/README.md)

A downstream answer also depends on the inner input, selection weights, output arithmetic and how the reader responds to the write. Closely overlapping spans admit opposite selected writes. These observations motivate a matched readout intervention and leave answer gains and individual predictive effects to that experiment. There are three fixed seeds, no sampling intervals here, and the checkpoints supply no convergence claim. [Projected-gradient protocol](../../nq_value_direction/PROSPECT.md)

HiPerGator CPU job **54246774** completed in **26 seconds**. It independently replayed **672** pairs for the same 24 checkpoints and checked the archived principal cosines and affinities. Two separately computed squared projector gaps agreed to within **3.22×10⁻¹⁵**. It opened no backbone, natural input or model outcome. [Exact aggregate](up-subspace-tail-54246774.safe.json) · [PDF figure](../../../../docs/demo/media/adapter-up-subspace-tail.pdf)
