# Do the projected loops survive the original geometry?

We found individual loop-like patterns in the original 48-dimensional coordinates, but their null comparisons vary across seed and source-position samples. At the final checkpoint the longest dot-query loop exceeds both null cutoffs in one of six seed-and-subsample combinations. Wider lexical does so in one of six. Neither final key family exceeds both cutoffs in any of the six combinations. The registered persistence check therefore does not support a consistent dot-query loop. This result leaves the previously observed connected-component separation in dot keys intact.

Each probe has 64 real text positions, two from each of 32 previously scored FineWeb-Edu hosts. Two fixed subsamples and three training seeds give six paired comparisons per arm at each of three checkpoints. The unit-space distances come from all 48 normalized coordinates. PCA gives a separate two-dimensional analysis on the same points. For each threshold, connect points inside that chord distance, fill a triangle when all three edges are present, and track when one-dimensional cycles appear and disappear. The longest lifetime is scaled by the median pair distance of its own view. The barcode illustration uses the example with the longest observed normalized full-space dot-query loop.

At initialization, the full-space normalized longest dot-query persistence ranges from 0.063 to 0.118. At the final step it ranges from 0.081 to 0.609, with mean 0.278. The two nulls randomize the orientation of the cloud across observations while preserving its centered covariance and mean in Euclidean space, then separately normalize the null points to the unit sphere. The latter changes the covariance spectrum by about 0.2 in L1 for final dot queries. The 95th-percentile cutoffs are finite-simulation comparisons. None of these comparisons establish the topology of a population of prompts.

The implementation reduces the edge and triangle filtration over the field with two elements. It reproduces the square's exact birth at its side length and death at its diagonal. Independent binary boundary-matrix ranks also matched the computed diagrams at all thresholds of multiple random small point clouds. All six HPG CPU jobs completed in 54415284 outside Bala.

```sh
mkdir loop-replay
tar -xzf loop-receipts.tar.gz -C loop-replay
python plot_loops.py loop-replay loop-replay/summary.json loop-replay/loops.png
cmp loop-replay/summary.json loop-summary.json
```

[Locked protocol](LOOPS.md) · [Full-space connectivity](RESULT.md)
