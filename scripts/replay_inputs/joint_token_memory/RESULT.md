# What jointly trained token memory learns on previously scored text

In a four-arm model trained from initialization, wider lexical retrieval had the lowest mean next-token loss on all three previously scored text panels. Dot retrieval recovered some correct continuation tokens that the original lexical bank missed, yet it assigned worse probabilities overall. These diagnostics help explain why the earlier result with a frozen language model cannot establish that the same geometric address rule improves joint pretraining.

| Previously scored panel | Targets | Source groups | Wider lexical PPL | Dot PPL | SiLU PPL | Product PPL | Dot loss reduction versus wider lexical, nats/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 131,072 | 795 | 642.79 | 652.16 | 651.09 | 650.35 | −0.01448 [−0.02496, −0.00422] |
| Books | 98,304 | 8 | 868.82 | 874.06 | 872.26 | 870.44 | −0.00601 [−0.01355, +0.00356] |
| Federal Register | 98,304 | 8 | 309.64 | 320.74 | 321.34 | 320.12 | −0.03522 [−0.04382, −0.02652] |

Perplexity is the exponential of pooled token NLL. Intervals resample source groups and the three paired training seeds. The estimates refer to GPT-2 tokenization, the small model, and 1,048,576 supervised targets per arm and seed. The four arms share 11,444,570 parameters, seed-specific initial decoder weights, and the exact exposure schedule. All 12 fits and opened score jobs finished using RTX PRO 6000 Blackwell GPUs outside Bala. Each inference query reads 16 recent and eight older positions from a causal memory of at most 1,024 tokens.

## More novel hits can coexist with higher loss

The dot shortlist contained at least one correct value at 20.39% of FineWeb-Edu targets and the widened shortlist at 33.91%. Among all targets, dot supplied a correct value missing from its lexical bank on 12.58%, compared with 11.59% under wider lexical. The same qualitative pattern holds on the other panels. Comparing the two arms therefore requires both total and novel coverage. A model can gain unique hits and simultaneously give up a larger number of hits elsewhere.

The trained decoder and live memory can each change token loss. Let C be cropped decoder NLL and F be final NLL. The difference between wider lexical and dot is

    F_wide − F_dot = (C_wide − C_dot) + ((C_dot − F_dot) − (C_wide − F_wide)).

On FineWeb-Edu the mean contributions are −0.00455 nats/token for the decoder term and −0.00993 for the live read. On regulatory text they are −0.02933 and −0.00589. These are an arithmetic decomposition of the trained systems. The paired source-and-seed intervals for the individual live-read differences cross zero on each panel. The intervention that moves equal vote mass from a correct candidate versus from a wrong candidate changes dot loss when the edit is possible, with mean penalties of 0.2511, 0.1821 and 0.2114 nats on edited FineWeb-Edu, book and regulatory positions. It holds gates, candidate positions and the fitted decoder fixed.

## What the direct address objective must show

A correct token outside the hard shortlist can receive a direct signal from a full-pool correct-mass objective. Whether that signal improves rank is a separate mathematical question. With four equal wrong candidates of weight one, two correct weights of 1.10 and 0.01 give 21.7% correct mass and one top-four hit. Moving those weights to 0.99 and 0.98 raises the correct share to 33.0% and leaves all four wrong candidates ahead. Lean checks this example for every positive shortlist size, as well as the fact that the largest correct score determines whether enough wrong scores outrank it. Ties need a specified boundary rule.


[Aggregation replay and proof checks](REPLAY.md) · [Scorecard](../../../docs/research/BENCHMARKS.md) · [Worked plots and explanation](https://www.raulv.dev/KAM/research-archive.html#joint-token-memory)

## Geometry in the directions used for search

On 32 previously scored FineWeb-Edu windows, measure 768 matching positions across five checkpoints and three seeds. Unit key covariance dimension drops from 28.37 to 1.32 for dot and to 3.26 for wider lexical. The covariance effective dimension reports how evenly variation is distributed across principal components. It is the squared sum of eigenvalues divided by the sum of their squares. For unit queries the corresponding final values are 2.13 and 2.45. A separately captured CPU trace reproduces the raw GPU dimensions to within 0.02240 across all four arms.

The SiLU transform leaves unit key dimension near 1.34. The product head combines a linear directional term with a normalized squared-coordinate term. Its linear keys show effective dimension 1.34 and mean unit-vector length 0.241. The squared coordinates have dimension 7.26 and mean unit-vector length 0.880. Squaring maps a vector and its negative to the same coordinates, so this second term can share a strong common direction while spreading its remaining variation across more components.

A low covariance dimension can coexist with points facing different directions. The norm of the mean unit key falls from 0.327 to 0.205 for dot, while it rises to 0.701 for wider lexical. The final dot-key PCA view has a distance correlation of 0.989 with the original coordinates but preserves only 13.2% of the ten nearest neighbors. The view supports a coarse geometric comparison. Clusters, loops and local connectivity require separate full-space tests. The public viewer fixes each final PCA plane across ages and offers all three paired seeds. The static view displays the second seed alongside averages.

For unit vectors, the squared length of their mean equals the mean pairwise dot score when the average includes self pairs. A query direction also splits into a common vector and a residual. If the common vector separates two keys by more than the maximum residual shift in their pairwise score, their order is preserved. All three finite facts are checked in [Lean](AngularScoreGeometry.lean). [Checkpoint viewer](https://www.raulv.dev/KAM/research-archive.html#unit-direction-trajectories)
