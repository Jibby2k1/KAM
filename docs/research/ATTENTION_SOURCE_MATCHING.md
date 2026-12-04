# Match evidence and background at the same causal distance

To check whether the early WikiSQL layer band uses table evidence, cut the same number of non-evidence tokens at similar distances from the answer. Keep the first table block intact in both comparisons. Use a separate anchor-only cut to estimate what that block contributes. The nearest background is fixed before model outcomes. [Development band result](WIKISQL_LAYER_BAND_DEVELOPMENT.md) · [Source-specificity protocol](../../scripts/replay_inputs/oracle_value_path/wikisql_band_source_specificity/PROTOCOL.md)

If evidence sender $e$ and background sender $b$ precede receiver $q$, their causal distances are $q-e$ and $q-b$. Their absolute mismatch is exactly $|e-b|$. This identity holds at every registered receiver. Matching the sender coordinates therefore matches the same distance difference throughout the answer suffix.

For two ordered evidence positions $x\leq y$ and two ordered background positions $u\leq v$, compare the sorted pairs $(x,u),(y,v)$ with the crossed pairs $(x,v),(y,u)$. The extra absolute-distance cost of crossing is twice the length of the overlap of $[x,y]$ and $[u,v]$. If both crossed distances satisfy a common maximum, the sorted distances satisfy it as well. Repeatedly swapping inversions reduces an arbitrary matching of two fixed sets to the sorted matching without increasing the cost. [Machine-checked distance, cost and distance-limit identities](AttentionSourceMatching.lean)

The experiment chooses only as many background positions as there are evidence positions. Given ordered evidence $e_1,\ldots,e_m$ and an eligible background pool $b_1,\ldots,b_n$, define $D(i,j)$ as the minimum cost to match the first $i$ evidence tokens using the first $j$ background tokens. Either skip $b_j$, or match $e_i$ to $b_j$ if their distance is within the specified limit.

$$D(i,j)=\min\left\{D(i,j-1),\ D(i-1,j-1)+|e_i-b_j|\right\}.$$

Initialize $D(0,j)=0$ and set impossible states to infinity. Keeping the lowest eight distinct solutions for each state gives the registered shortlist. The first solution gives the distance control. A separate stock-only measurement can choose a candidate with a closer attention-mass profile. The distance identity constrains geometry. Attention mass also depends on the queries and keys, which the model measures separately. [Lean compiler audit](attention-source-matching-lean-audit.txt)
