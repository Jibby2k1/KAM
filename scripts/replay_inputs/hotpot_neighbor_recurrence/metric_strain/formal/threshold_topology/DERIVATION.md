# Average distance preservation can miss a connectivity change

Put $n>0$ labelled families at 0, another $n$ at 4, and one probe family at 1. Move the probe to 2. Connect any pair whose distance is less than 1.5. Initially the probe joins the left group, so the graph has two components. After the move it is distance 2 from either group, and the graph has three components.

| Pair across groups | Count | Early distance | Late distance |
| --- | ---: | ---: | ---: |
| Left–right | $n^2$ | 4 | 4 |
| Left–probe | $n$ | 1 | 2 |
| Right–probe | $n$ | 3 | 2 |

Within-group distances are zero. Only $2n$ pair distances change, each by one unit. The squared error sum is $2n$ and the late squared distance sum is $16n^2+8n$. The relative RMS error is therefore $1/\sqrt{8n+4}$ and can be made arbitrarily small. A fixed scale of one suffices. The same scale is fitted exactly by any training half that contains both stationary groups and excludes the probe.

For a stationary family, its own group comes first, the probe comes next, and the other group comes last, both before and after the move. The entire distance ordering, including ties, stays the same. With an unchanged label tie-break, all $2n$ of these families retain every neighbor for any fixed valid $k$. The average fraction retained across all families is at least $2n/(2n+1)$. At $n=1{,}000$, relative distance error is about 1.12% and average neighbor retention is at least 99.95%, while the component count still changes at 1.5. [Worked figure](../../../../../../docs/demo/media/rms-connectivity.pdf)

## Which error controls finite topology?

For two clouds with the same labels, let $\varepsilon$ bound the largest change in any pair distance after aligning distance units. Every simplex present at threshold $t$ in the first Vietoris–Rips filtration is present at $t+\varepsilon$ in the second, and conversely. The resulting interleaving bounds the bottleneck distance by $\varepsilon$. In the toy example the count changes at one fixed threshold even though the average error shrinks. The uniform error remains exactly one. [Chazal, de Silva and Oudot, theorem 5.2](https://arxiv.org/pdf/1207.3885#page=13)

The last 2Wiki checkpoint interval has a maximum held pair error of **0.01491754** across the 12 separately fitted 74-family clouds. With the measured rescaling in each fold, any persistence interval longer than **0.02984** in either measured cloud would require a counterpart under this bound. This statement concerns the two distance matrices in each fold. Actual components and loops are a separate measurement. [2Wiki distance result](../../../../twowiki_neighbor_replication/metric_strain/RESULT.md)

Lean verifies the eleven underlying finite statements, including exact sums over labelled vertices, exact adjacency and component membership, the stationary distance preorder, and arbitrarily small ratio. The remaining neighbor average uses the checked preorder. Replay the proof and exact standard axiom audit with `sh check.sh /path/to/built/mathlib /absolute/path/to/lean`. [Lean source](ThresholdTopology.lean) · [Axiom audit](lean-axioms.txt) · [Plot source](plot_counterexample.py)
