# How the learned gate changes during pretraining

A cache vote assigns probabilities to candidate bytes. The gate decides how much probability the model takes from its ordinary decoder to spend on this vote. In both learned arms, the gate starts at 10% when a record exists, and the model can change both the vote and the gate over training. The product model ends up assigning about 53% of total mass to the cache, and the affine model assigns 60%, averaged across three seeds and 1,024 paired validation positions from 57 articles. At initialization the mean including empty banks is 9.9%.

The product gate averages 55% on cases supported exclusively by distant records, 58% when both parts of the cache contain the correct byte, and 44% when the cache contains no correct byte. The last group still pays a reserve penalty. These labels use the actual next byte and serve only to analyze predictions after scoring. They are unavailable to the gate during inference.

![Three views of learning. The learned gates grow, a two-dimensional projection mixes the four cache-support types, and neighborhood agreement above an article-matched shuffle rises in the full activation space.](../../../docs/demo/media/native-learning-geometry.png)

The middle panel shows 96 randomly selected coordinates from one seed. Points represent final product-model activations. The two components explain 49–53% of pooled activation variance across seeds, and they preserve only 37% of the final product model's ten nearest neighbors on average. The colored support types overlap visibly. Treat apparent arcs as a view of the projection. The figure supplies no topological evidence for loops.

The right panel checks neighbors in all 64 dimensions. Neighbor agreement above the within-article shuffle starts at 4.1 percentage points in all three arms and ends at 6.2 points for the fixed cache, 5.0 for affine, and 5.4 for product. Some support structure is present even before training. Shared article features or the immediately visible bytes can help produce it. In the product arm, linear CKA to the fixed-cache model at the same age is 0.90 by the final checkpoint. The geometry therefore supports measuring a change in how much the model uses memory. Specialized circuitry would require a causal perturbation of the corresponding representation. [Method details](METHODS.md) · [Geometry replay](geometry.py)

## Which records get more trust?

The heatmaps bin the same validation targets by two quantities visible to the gate. Confidence is the decoder's highest probability across all bytes. Match depth is the cache-weighted common suffix length divided by eight. The left side shows the fraction of total probability given to the cache. The right side shows how often the cache places more probability than the decoder on the observed byte. The latter is an observed-target diagnostic whose sign matches the fixed-component gradient at zero memory weight. It can depend on the decoder and vote, which differ by arm. Counts are paired seed-target instances, and cells with fewer than 40 are omitted.

![Validation reliability surfaces. In both arms, cache benefit tends to be more frequent when its matching suffix is longer. The percentage allocated to the vote changes with both match depth and the decoder's confidence.](../../../docs/demo/media/native-gate-surface.png)
