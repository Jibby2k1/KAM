# The local correction overpredicts its recovery on WikiSQL

Across 16 opened WikiSQL families and three frozen readers, moving an equal-size correction from the question rows to rows after the answer options start did not pass the placement criterion. The exact weakest-answer gain over the question-only placement was **+0.005 logits [−0.025, +0.042]**. Spreading the same row budget across the boundary gave the largest point gain over protected, **+0.067 [0.029, 0.112]**, while its contrast against question-only touched zero. The placements use 7–18 rows per example, the same four coefficients, and the same norm limit.

![The local surrogate overpredicts the exact weakest-answer improvement at each placement.](../demo/wikisql-correction-headroom.png)

The label-informed oracle maximizes the lowest of four gold margins, covering the original table and its answer-reversing edit in both option orders. Each placement contributes four finite-difference directions. For any probability weights on the four answers, their weighted margin is an upper bound on the minimum. Cauchy–Schwarz bounds the change in that average under the coefficient radius. The primal and dual values agreed to less than \(6\times10^{-13}\) logits for every local problem. The optimization therefore nearly attained its own surrogate optimum. [Lean proof of the weighted bound](MarginCertificate.lean) · [Axiom audit](MarginCertificate.audit)

| Placement | Locally predicted gain | Exact gain | Exact half-dose gain | All four correct |
| --- | ---: | ---: | ---: | ---: |
| Question rows | +0.119 | +0.034 | +0.024 | 36/48 |
| After options begin | +0.122 | +0.039 | +0.026 | 35/48 |
| Split across boundary | +0.139 | +0.067 | +0.032 | 36/48 |
| Unmodified protected | — | 0 | 0 | 34/48 |
| Full Flash | — | +0.252 | — | 37/48 |

Gains use the weakest gold margin. Full-dose replay differed from the finite-difference surrogate by **0.068–0.071 logits RMS per family**, averaged over seeds and families. The solver certificate applies to the surrogate. It gives no bound on the frozen reader's exact nonlinear scores. In the strongest point-estimate placement, exact replay realizes about half the local predicted improvement and about 27% of the full Flash point-estimate gap. The Flash weak-margin interval over families includes zero. Each case here can use its own answer-informed coefficients, so this is an intervention diagnostic rather than a trained rule or a held transfer result.

HPG **55254111** finished all three replays on RTX and CPU job **55254656** reduced them with whole-family resampling. All stock margins reproduce exactly. The option-only gate misses and the split result remains a development observation. [Numerical decision](wikisql-correction-headroom.json)

Dense replacement in blocks 9–16 gives a larger **+0.318 [0.089, 0.593]** weakest-answer gain on the same opened families. Its irrelevant-edit control exceeds the frozen drift limit. [Layer and position comparisons](WIKISQL_BAND_REACH.md)
