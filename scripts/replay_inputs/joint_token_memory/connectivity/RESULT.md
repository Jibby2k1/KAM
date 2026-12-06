# Key groups in the original 48 dimensions

Dot-trained keys develop a separation between typical local spacing and the larger threshold needed to connect almost the whole sample. This is visible in the original coordinates, and the two-dimensional projection exaggerates its size. Each point is a normalized key recorded at one of 256 fixed text positions, eight positions per window from 32 opened FineWeb-Edu hosts. The matched dot and wider lexical models share three seeds, training exposure, and probe positions.

A graph connects each pair of points inside a chosen distance. As the distance grows, its connected components merge. The minimum spanning tree gives exactly the merge heights. Divide the first threshold that puts 90% of the points in one component by the typical merge height, measured by the median tree edge. A high ratio means many points connect locally at smaller distances while larger groups join much later.

| Key space | Step | 90% / median distance | 90% threshold | Median merge |
| --- | ---: | ---: | ---: | ---: |
| Shared initialization | 0 | 1.15 | 1.043 | 0.909 |
| Dot | 256 | 5.06 | 0.983 | 0.194 |
| Dot | 1,024 | 6.50 | 0.925 | 0.142 |
| Wider lexical | 256 | 2.00 | 0.765 | 0.382 |
| Wider lexical | 1,024 | 1.34 | 0.521 | 0.390 |

All three trained dot fits exceed both null 95th percentiles. The exact covariance and mean-preserving cloud has an average 95th percentile of 1.26. Putting the randomized points back on the unit sphere raises it to 2.14 and changes the normalized covariance spectrum by 0.419 in L1 on average. The initialization ratios also exceed both nulls by small amounts. The change in effect size and the matched lexical comparison matter more than crossing the threshold alone.

The final dot-key PCA plane gives a ratio of 50.13, compared with 6.50 in the full measured space. Most of the increased full-space ratio comes from closer typical merges. The absolute 90% distance falls from 1.043 to 0.925. This is evidence about relative connectivity on a particular probe. It leaves the semantic meaning, behavior under source transfer, and the presence of loops unresolved.

For unit vectors the squared chord distance is twice one minus the cosine similarity. Thus a chord-distance graph has exactly the same edges as the graph at the corresponding cosine threshold. The Lean audit also verifies a two-sided edge bound when measured distances have bounded errors.

## Reproduce the figure

HPG CPU array 54413357 completed all six matched fits outside Bala. It records fixed-probe component profiles, the exact covariance control, the sphere-projected control, and PCA. This replay recomputes the figure and summaries from compact receipts.

```sh
mkdir replay
tar -xzf connectivity-receipts.tar.gz -C replay
python plot_connectivity.py replay replay/summary.json replay/plot.png
cmp replay/summary.json connectivity-summary.json
```

[Protocol](CONNECTIVITY.md) · [Lean file](ConnectivityGeometry.lean) · [Course explorer](https://www.raulv.dev/KAM/research-archive.html#full-key-connectivity)
