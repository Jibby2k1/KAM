# Centering survives calibration on both opened panels

A rank-eight adapter changes scores for each possible next token. We averaged its correction across 153,600 development positions for each fit and subtracted that fixed vocabulary vector. We then calibrated each prediction rule on development data. The corrected adapter retained the same contextual count partner.

![Loss savings against three alternatives](centering.png)

|Panel|Scorer|Savings over original adapter|Savings over bypass|Savings over whole backbone|
|---|---|---:|---:|---:|
|RFC|Dot|3.09 [1.46, 4.27]|10.00|−1.11|
|RFC|Radial|3.15 [1.56, 4.31]|9.99|−1.29|
|CORDIS|Dot|2.25 [1.13, 3.30]|6.55|0.24|
|CORDIS|Radial|2.31 [1.16, 3.39]|6.66|0.69|

Values are millinats per target at independent temperatures. The four gains over the original adapter also held at a common temperature and in both length-matched controls. This links the loss improvement to which token scores changed. A shift shared across contexts can hurt even when the remaining correction helps.

**The joint test failed.** Of 80 primary comparisons, 62 resolved favorably and 18 remained unresolved. Gains in log rank were less consistent. Centering the cross-entropy and reassigned-count controls left some comparisons unresolved, so correctly paired count training is still unproven as a necessary ingredient. The restored-size check passed 12 of 16 comparisons. None of eight whole-backbone comparisons resolved. These data establish no radial advantage or fresh transfer.

Each opened panel has 1,024 works of 150 prediction targets. We crossed six starts and four orders per scorer. The audit verified 1,440 summaries, 96 support rows and all [104 adjusted comparisons](centering.csv). It could not independently refit temperatures from individual logits. The 24 jobs used 1,233 L4 seconds.
