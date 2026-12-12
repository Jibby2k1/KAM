# What changes when an earlier signal disappears?

On arXiv, the largest advantage of an explicit mixing indicator appeared on positions where it was inactive both now and one token earlier. We removed every indicator addition at evaluation, keeping the trained weights and the token combinations unchanged. A causal model can register that change on these positions only through older inputs.

For each target, subtract the marked model's loss from the unmarked baseline loss. This total gain is the sum of two differences.

* **Removal cost** measures how much worse the marked model gets when its indicator is removed.
* **Remaining gain** compares the unmarked baseline with the marked model after removal. These models then receive the same input rule but have different trained weights.

The control uses an unrelated indicator with the same activation count by position and source. Compare removal costs on the intersection where both indicators were off at both positions. This keeps either removal from changing the current input. The control does not match temporal run lengths.

![History removal and remaining gain](history.png)

| Decoder and panel | Original gain | History removal cost | Gain left | Real minus sham cost on shared subset |
|---|---:|---:|---:|---:|
| Dot · XSum | 7.74 | −0.69 [−2.48, 0.39] | 8.43 [1.49, 14.70] | −0.79 [−2.09, 0.17] |
| Dot · arXiv | 19.93 | 4.81 [2.28, 7.77] | 15.12 [3.23, 27.72] | 4.32 [2.09, 6.98] |
| Radial · XSum | 4.27 | −0.53 [−1.66, 0.47] | 4.79 [−3.18, 9.69] | −0.66 [−1.63, 0.26] |
| Radial · arXiv | 19.59 | 4.91 [2.36, 7.61] | 14.68 [3.88, 24.33] | 4.32 [2.41, 6.42] |

All changes are millinats per target. XSum had 108,628 and arXiv 106,011 inactive pairs per start, counting an absent predecessor as inactive. In the last column we also required the sham to be off twice, leaving about 39,580 and 37,435 targets per start respectively. The arXiv excess over sham held in all nine starts. Even restricting arXiv to inactive pairs with actual prior mix exposure, gains left averaged 16.00 for dot and 15.62 for radial, descriptively. On prefixes without exposure, removal changed no prediction.

## Why keep the indicator at inference?

Across **all 307,200 targets** per panel, removal also strips the current signal where active. It cost dot and radial 31.34 and 31.52 on arXiv and 20.81 and 21.39 on XSum. Removing the sham cost 0.13 and 0.14 on arXiv and 0.40 and 0.35 on XSum. The overall real costs exceeded the original all-token gains in every cell. Keep the indicator for full evaluation.

Persistence cleared the rule on arXiv for both decoders and on XSum for dot only. The history cost was unresolved on XSum. Neither full erasure nor a common effect across all four cells was established. The residual difference reflects how the fits learned under different inputs, without identifying which weights changed usefully. Withholding a learned signal creates distribution shift, and the sham does not preserve activation runs. Both panels had already been examined. These results support neither a fresh transfer claim nor a radial-specific advantage.

## Audit and data

All 54 fits reproduced prior training and prediction checks, sham assignments, norms and event aggregates. We verified every mask count and recovered all 100 reported contrasts from the score means. For each cell we resampled nine starts and 64 contiguous window blocks in 40,000 paired crossed draws. The table and figure use Bonferroni-adjusted two-sided 95% intervals over 20 comparisons. A positive call required a positive lower limit and at least eight favorable starts. Other intervals in the CSV are descriptive.

[Plan](PLAN.md) · [Scores](scores.csv) · [Contrasts](contrasts.csv)

In the CSV, G is original gain, H real removal cost, R gain left and S sham removal cost. The subset names off_off and both_off_off denote the true and shared inactive pairs. Earlier and never split the true inactive pairs by prior exposure.
