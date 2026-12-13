# Does radial contribute beyond a second dot model?

Combining counts, dot and radial lowered perplexity from 120.94 with counts alone to 98.48 on grants, and from 109.51 to 93.84 on meetings. Replacing radial with a second dot fit gave 98.60 and 94.18. The extra radial gain cleared the adjusted interval on meetings only. The joint test remains unresolved.

| Predictor | Grant perplexity | Meeting perplexity |
|---|---:|---:|
| Two-token counts | 120.94 | 109.51 |
| Anchor dot alone | 148.89 | 161.07 |
| Candidate dot alone | 147.99 | 163.26 |
| Candidate radial alone | 146.69 | 158.70 |
| Counts + anchor dot | 100.68 | 95.36 |
| Counts + anchor dot + second dot | 98.60 | 94.18 |
| Counts + anchor dot + radial | 98.48 | 93.84 |

Lower is better. Perplexity exponentiates the mean token loss over 24 matched training triplets. Neural probabilities use development calibration. The table compares predictions. Combining predictors adds storage and evaluation cost.

## How much credit goes to radial?

Most of the gain comes from combining the neural and count forecasts. On grants, adding radial to the original blend saved 22.06 millinats. Adding another dot model instead saved 20.85. On meetings those savings were 15.99 and 12.41. Both candidates carry information useful for prediction beyond the closest blend of counts and the anchor. Whether radial consistently contributes more depends on the panel.

| Loss saving in millinats per target | Grants | Meetings |
|---|---:|---:|
| Full radial mixture vs counts | 205.43 [201.65, 207.85] | 154.42 [149.66, 158.15] |
| Full radial mixture vs counts + anchor | 22.06 [19.31, 25.78] | 15.99 [10.72, 21.38] |
| Full radial mixture vs two-dot mixture | 1.21 [−0.61, 2.94] | 3.59 [1.13, 6.31] |
| Restoring radial mixture from its projection | 26.48 [23.93, 29.87] | 18.03 [13.67, 22.68] |
| Extra restoration saving over second dot | 1.02 [−0.49, 2.36] | 3.30 [1.18, 5.77] |

Eight of ten adjusted lower bounds were positive. All four order means and five common start means were favorable on every test. The two grant intervals spanning zero prevent a joint win. Even with the positive meeting estimates, the standalone radial model also beat its dot counterpart on that panel. This experiment does not separate individual model quality from ensemble diversity.

![Loss saved relative to the closest blend](split.png)

On grants the radial restoration saving rose from 12.17 to 35.42 millinats across the five distance groups. On meetings it peaked at 22.52 in group four and fell to 16.67 in group five. Distance is a measure of departure from a simple forecast. Usefulness depends on where the probability goes.

All 48 candidate fits reproduced the original training and evaluation records. The 24 anchor fits shared the paired orders and used independent starting weights. Independent indexing verified the ten estimates and all interval endpoints. Eight single-GPU jobs used 3,555 L4 seconds.

## Why compare against two dot models?

Adding another neural prediction can help just because two fits make different mistakes. Here we keep the counts and one trained dot model fixed. We compare adding a second dot model with adding radial. Those two candidates start with identical weights. The anchor dot model starts from independent weights. All three see the same training order.

The count model C uses the last two tokens when available. D is the anchor dot model. For each training pair, choose a neural share a on development data alone. The baseline prediction is B = (1 − a)C + aD. Given candidate X, split the neural share in half to obtain

$$
P_X = (1-a)C + a(D+X)/2.
$$

A duplicate of D must leave the baseline unchanged. Both candidate models use the same share. Increasing that share when the new model looks better on the evaluation panel is excluded.

## Which changes can a different mixing weight reproduce?

The line segment from C to D contains all predictions that can be made by changing the weight alone. For every prefix, project the new prediction onto this segment. The distance between two probability vectors uses the Fisher metric fixed at B. This weights each squared probability change by the inverse of its baseline probability.

$$
Q_X=C+t(D-C),\qquad t=\operatorname{clip}_{[0,1]}\frac{\sum_i(P_{X,i}-C_i)(D_i-C_i)/B_i}{\sum_i(D_i-C_i)^2/B_i}.
$$

If the endpoints coincide we use t = 0. The calculation uses the full vocabulary and never consults the target when choosing t. The saving from restoring the part off the line is the average of log(P_X(y)/Q_X(y)) over targets y. The [formal derivation](proof/README.md) explains the closest-point property and the exact loss split. This distance is a local quadratic measure. The projection is a diagnostic that still needs the candidate at inference. A large distance alone says nothing about whether the residual helps.

[Try three words and change the correct answer](https://www.raulv.dev/KAM/projection-lab.html).

## What counts as evidence?

On each panel we require the radial blend to beat counts, the original count–dot blend and the two-dot blend. It must also improve over its projection and beat the second dot model on that improvement. Every lower bound must be positive with positive means for every order and at least five common starts. The ten intervals use paired resampling over six starts and four batch orders, 200,000 draws and Bonferroni adjustment at family level 95%. Both panels are fixed and previously scored.

We use 1,024 [CORDIS project objectives](../grant-objectives/README.md) and 533 [MeetingBank transcripts](../teacher-removal/README.md) with equal city weights. The sources are the [European Commission H2020 catalogue](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip) and [MeetingBank](https://doi.org/10.5281/zenodo.7983743). Reusing these texts limits conclusions about transfer. Changing the order or seed can move all three predictors. Calibration, individual quality and diversity may all affect the result. The experiment does not estimate conditional mutual information or establish use of distant context.

In the tables, C denotes counts, D the anchor, B the development blend, P the full mixture and Q the projection. The reference column gives count context length. Only the two-token version determines the decision. The scatter uses quintiles defined on pooled candidate development distances within each triplet. The tokens in the two candidates’ bins can differ. Raw bin counts include repeated appearances over fits.

[Scores](scores.csv) · [Tests](tests.csv) · [Development fits](development.csv) · [Rare targets](rare.csv) · [Clipping](clip.csv) · [Distance bins](bins.csv) · [Individual predictions summarized by fit](cells.csv) · [Checks](audit.log)
