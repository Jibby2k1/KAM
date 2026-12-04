# Does SiLU curvature matter on the native reader?

At one site in the top-four SiLU adapter, removing only the nonlinear part changed strict HotpotQA retrieval by **+0.17 points at update 64** and **−0.52 points at update 256**. The mean gold-oriented answer margin rose by **0.00407 logits** early and fell by **0.00152 logits** late. This is evidence for a small change in how the trained reader responds to the removed component over time. The strict retrieval estimates are compatible with zero. [Protocol](../../scripts/replay_inputs/live_token_even_intervention/PROTOCOL.md) · [Full aggregate](../../scripts/replay_inputs/live_token_even_intervention/even-development.safe.json)

Use the three existing paired-seed top-four SiLU fits at updates 64 and 256, with the original 192 HotpotQA questions and 24 PG-19 books. Intervene only in the query branch at layer 23, numbered from zero. At that site, write its SiLU activation as a sum of $a/2$ and $a\tanh(a/2)/2$, where $a$ is the bias-free input projection. The **removal** condition feeds the same trained query output map the first term alone. The **amplification** condition adds one more nominal dose of the second term. The original key and value projections, score calculation, selection rule and suffix stay active. All original stock HotpotQA margins and PG-19 window losses reproduced exactly for all six weight files before the treated results entered the aggregate. [Original training and scores](LIVE_TOKEN_FACTORIAL.md) · [Exact operator trajectory](LIVE_TOKEN_OPERATOR_TRAJECTORY.md)

## Small native effects at both ages

![Pointwise paired margin shifts and the realized cosine of the amplification](../demo/media/live-token-even-intervention.png)

[Vector figure](../demo/media/live-token-even-intervention.pdf)

| Update and intervention | HotpotQA margin change [paired 95% interval] | Strict retrieval change, points [paired 95% interval] | PG-19 NLL change, nats/token |
| --- | ---: | ---: | ---: |
| 64, removal | +0.00407 [+0.00027, +0.00781] | +0.17 [−0.52, +0.87] | +0.000070 |
| 64, amplification | +0.00239 [−0.00119, +0.00608] | +0.17 [−0.87, +1.22] | +0.000051 |
| 256, removal | −0.00152 [−0.00521, +0.00217] | −0.52 [−1.22, 0.00] | +0.000019 |
| 256, amplification | −0.00260 [−0.00608, +0.00087] | −0.35 [−1.04, +0.35] | +0.000010 |

All effects are changes from each fit's unedited stock at that age. Strict retrieval counts a question only if both option orders are correct. Stock was **390/576 at 64** and **392/576 at 256**. Removal moved those counts to **391/576** and **389/576**. The late-minus-early change in the removal's gold-oriented margin effect was **−0.00559 [−0.01074, −0.00043]**. It had the same sign in all three fits. The corresponding strict retrieval interaction was **−0.69 [−1.74, +0.17] points**. All NLL change intervals include zero. The pointwise intervals resample whole questions or books with the training fits fixed. This development replay reuses the original evaluation panels and acts at one of the four trained adapter sites.

## The size and direction of the perturbation tell different stories

The native query displacement from removal grew from **0.00101–0.00130** RMS coordinates across fits at update 64 to **0.00237–0.00318** at 256. The nominal amplification stayed within **1.2%** of removal's displacement norm in all six fit–age cells. Its cosine to the realized even direction was **0.16–0.31** at 64 and **0.70–0.82** at 256. Native BF16 projection and addition substantially changed the direction actually delivered by the nominal opposite edit. Interpret the amplified effect at its measured direction. The removal remained aligned with the realized negative even direction by construction.

The follow-up measures query displacement in the geometry of the keys it scores. A query perturbation changes the score gap between two keys by its projection onto their difference. The same query edit changed one key in 1.13% of observed final-query shortlists early and 1.71% late. HPG array **54053816** and CPU aggregation **54053817** completed on available non-Bala resources. [Final-query shortlist geometry](LIVE_TOKEN_EVEN_ROUTE.md) · [Generated parity check and native runner](../../scripts/replay_inputs/live_token_even_intervention/PROTOCOL.md)

The four-age native value replay finds an average final-residual distance of **0.00321** at update 64 and **0.00594** at 256 among presentations where all four head shortlists stay fixed. The average absolute change in gold weight on stable heads is about **0.0015 percentage points** across the four ages, with zero-gold heads included. The exact follow-up found one family that admits the registered represented evidence-specific edit in both answer orders and at least two fits. The 48-family gate closes this site before any new answer assessment. [Native evidence weights and residuals](../../scripts/replay_inputs/live_token_even_route/WEIGHT_OBSERVATION_RESULT.md) · [Exact eligibility result](../../scripts/replay_inputs/live_token_even_route/JOINT_OPPORTUNITY_RESULT.md)
