# The bound predicted a gain over the inverse. Ordinary blending still won.

The inverse turns the neural probabilities and a fixed count predictor into a corrected forecast. We raised the ratio of corrected to raw probability to the power 1.2, multiplied by the raw prediction and normalized. The sharp bound predicted an additional saving over the original inverse on these previously examined labels. **The primary candidate failed every comparison with the three required competitors on loss and log rank.**

![Corrections, controls and limits](tilt.png)

|Panel and scorer|vs anchored inverse|vs anchored blend|vs ordinary blend|vs ordinary at 1.2|
|---|---:|---:|---:|---:|
|RFC dot|16.35|−208.88|−197.77|−29.95|
|RFC radial|16.47|−209.83|−198.54|−29.00|
|CORDIS dot|16.62|−213.02|−206.70|−35.34|
|CORDIS radial|16.84|−215.80|−209.83|−36.32|

Positive numbers give the anchored 1.2 forecast’s savings in millinats per target. Across 192 fit and source combinations the smallest gain over the corresponding inverse was 14.00 millinats at 1.2 and 61.53 at 2. The guaranteed minima were 4.19 and 20.97. Doubling was diagnostic only. It also lost to calibrated blending.

The guarantee concerns a specific comparison on observed outcomes. The gap to the stronger control remains large. Keep the calibrated blend as a baseline. Each panel has 1,024 previously examined works. The independent check verified the two-line repair of a variable name collision during multi-batch evaluation, archived predictions and all [144 adjusted intervals](tilt.csv) from 50,000 crossed draws. Each scorer used six starts and four orders. The corrected 24 jobs consumed 8,022 L4 seconds. The original failed or cancelled jobs remain recorded separately.
