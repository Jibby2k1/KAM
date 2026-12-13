# The network learns to complement a count model

The same next word can be common after one phrase and surprising after another. We tested whether the training benefit came from matching a word to that particular context. We replaced the count model’s training score either with token frequency or with another occurrence’s score for that exact token. The shuffle preserved all score distributions within token, training source and excluded fold. It changed 4,778,861 of 4,915,200 training values.

Every combined predictor used the same count model at evaluation. Only the training signal changed. With probability p from the network and c from the training count reference for the observed token, the full objective multiplies the ordinary loss gradient by (1 + p/(p+c))/2. The count model sees only training windows outside the current fold. This gives relatively more training weight to examples where the network contributes a larger share.

![Loss savings of context training against three training controls](context.png)

## Did it improve predictions?

Positive values below mean lower calibrated log loss in millinats per token relative to ordinary training. Perplexities compare the two equal blends. Brackets are adjusted intervals.

| Panel | Scorer | Equal blend saving | Network alone saving | Blend perplexity, ordinary → matched |
|---|---|---:|---:|---:|
| RFC | Dot | 11.11 [7.04, 14.09] | −23.34 [−32.33, −15.74] | 123.89 → 122.52 |
| RFC | Radial | 11.29 [8.00, 14.85] | −22.00 [−30.21, −15.87] | 123.56 → 122.17 |
| CORDIS | Dot | 6.31 [4.68, 7.79] | −32.00 [−36.58, −28.25] | 93.95 → 93.36 |
| CORDIS | Radial | 5.97 [4.13, 7.60] | −32.83 [−36.60, −29.07] | 93.82 → 93.26 |

**The correct pairing mattered for the blend.** All four comparisons passed for log loss and log rank against ordinary training, frequency alone and shuffled context. Neither simpler control recovered the gain. Against the shuffled training control, the blend saved 20.78 and 20.17 millinats on RFC and 8.81 and 8.24 on CORDIS for dot and radial respectively.

Top-one accuracy changes against ordinary blends were under 0.01 percentage points in magnitude, with all four intervals including zero. The network alone lost ground against ordinary training in all four cells. This pattern is consistent with specialization for a partner. We have no evidence here for a radial advantage or transfer to unseen sources.

## Scope and verification

Both panels had already been studied. Each has 1,024 documents with 150 targets. We crossed six starts and four orders, used 4,096 updates and paired bootstrap draws over starts, orders and documents or 166 CORDIS funding calls. The 50,000 draws use a single family adjustment over 120 tests. Estimates condition on the selected training data and reference.

The 24 successful paired jobs used 11,033 L4 seconds. An earlier set failed to launch when storage filled. Independent checks verified 192 new receipts, the 48 original full trajectories, all controls, 2,880 paired effects and 240 interval endpoints. The reference implementation had an empty-lookup edge case on synthetic inputs with entirely unseen prefixes. A separate corrected replay matched all training reference values and both evaluation panels.

[Analysis rules](STATS.md) · [Scores and accuracy](scores.csv) · [All intervals](tests.csv) · [Independent checks](independent-audit.log)
