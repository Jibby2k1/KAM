# How do the connected components of evidence-score profiles change during training?

Two sources show that learned evidence-score profiles keep more nearest neighbors across later saved checkpoints. A single outlying family can still alter threshold connectivity while making a small contribution to the average distance error. Measure the entire component-count curve and the connection thresholds of the named families. This is an analysis of finite profile geometry on the existing cohorts. [HotpotQA distance comparison](../hotpot_neighbor_recurrence/metric_strain/RESULT.md) · [2Wiki distance replication](../twowiki_neighbor_replication/metric_strain/RESULT.md) · [Exact counterexample](../hotpot_neighbor_recurrence/metric_strain/formal/threshold_topology/DERIVATION.md)

## Fixed source and checkpoints

Reuse the 138 admitted HotpotQA development families, 148 admitted unlinked 2Wiki families, both query maps and the three original fixed fits. Retain all 32 mirrored layer–head evidence-score coordinates. Use only the already authenticated profile projections and role masks. Preserve the original paired halves and distance convention for fitting one scale for each transition and predicting the distances in the other half. Replay the original aggregate on these profiles and require exact ancestry and numerical parity before computing components. Report updates 64→128, 128→192 and 192→256 in their original order for every cell. The last interval is the interpretive focus.

## Measure components and their identities

For a cloud, connect two families when their RMS profile distance is at most a threshold $t$. Sort the $n-1$ finite component merge levels, allowing ties and zero-length merges. These are the weights of a minimum spanning tree. For each held half compare the scaled earlier merge levels $a_i$ and the later levels $b_i$ by their sorted order. Across the full threshold range, the exact quantity

$$
\int_0^\infty\left|C_{\mathrm{early}}(t)-C_{\mathrm{late}}(t)\right|\,dt
=\sum_i |a_i-b_i|
$$

is the integrated change in the number of components. At any threshold the difference counts precisely the sorted pairs whose merge interval straddles that threshold. Integrating counts each interval by its length. Reproduce the same area by sweeping both sorted merge lists directly. Report the area, its ratio to $\sum_i b_i$, the largest absolute shift and the signed last merger shift. The comparison is between ordered merge levels.

A named pair of families may join at a different threshold even when both clouds have the same component counts. For every labelled pair, measure the smallest threshold at which some path connects them. This is the minimum over paths of the largest edge distance. Report the absolute RMS and maximum change in the original distance units of these connection thresholds. Validate the thresholds on generated data against an independent minimax-path computation. The largest original pair-distance residual bounds both the ordered merge shifts and the labelled connection shifts, since every path in one graph becomes available in the other after increasing the threshold by at most that residual.

## Interpretation and release

Report per-source, fit, arm and fold results with all cells retained, alongside the earlier profile motion and mean strain. A smaller error on the last transition indicates more stable component merger geometry over the observed checkpoints. Agreement of component counts and agreement of which families connect are distinct measurements. These are descriptive comparisons on the fixed model fits. They concern connected components across thresholds and leave one-dimensional holes and downstream causal behavior to separate tests.

The owner CPU writes one aggregate with finite geometric summaries and pinned ancestry. Individual profiles, per-family connection thresholds, graph edges and outcome fields stay in the owner archive. The method uses no inference, new fit, or model answer labels. The public paper and course can compare actual finite component stability against the toy example without claiming a population topology.
