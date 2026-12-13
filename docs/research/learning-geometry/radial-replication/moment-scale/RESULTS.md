# Adam remembers the scale of the first 32 updates

![Loss savings against unchanged training with 108-comparison adjusted intervals](moments.png)

We multiplied the running gradient average by 0.14 and the running squared-gradient average by 0.0196 once. This leaves their ratio with the square root in the denominator nearly unchanged before the next gradient arrives. It gives new gradients more influence thereafter.

| Updates | Dot loss saved | Radial loss saved |
|---|---:|---:|
|128|43.49 [37.23, 50.07]|42.62 [35.24, 51.78]|
|512|8.49 [4.16, 12.63]|8.43 [3.08, 14.33]|
|4,096|2.78 [−5.09, 6.90]|2.21 [−5.84, 8.15]|

Savings are calibrated millinats per token. Loss and rank passed together at 128 and 512. Top-one accuracy cleared its separate test at 128 only. Neither final prediction test resolved. We did not test a difference between checkpoints.

The next step grew by about 28% and aligned more closely with the negative gradient. Shrinking only the first average aligned it even more closely but cut its length to about a third and hurt early predictions. Shrinking only the second average gave a fivefold step and helped early despite weaker alignment. Alignment by itself cannot explain the ordering.

The paired analysis resamples six starts, four orders and 1,024 previously examined RFCs with 50,000 draws and 108-comparison adjustment. Extreme quantiles are approximate. The scale was informed by earlier work. This gives no evidence of an advantage unique to radial scoring or transfer to new sources.

[All comparisons](tests.csv) · [Decisions](decision.log) · [Independent audit](independent.log) · [Statistics](STATS.md)

[Perplexity, accuracy and rank](scores.csv)
