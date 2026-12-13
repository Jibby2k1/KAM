# The benefit changed sign when we matched later step lengths

We changed how strongly Adam remembered squared gradients at one update, multiplying that memory by 0.0196. We matched the first adaptive displacement to the ordinary length. We then started two copies from those same changed weights. One kept the edited optimizer history and the other regained ordinary history. Both saw identical data for the next 31 steps. We repeated this comparison while forcing every adaptive step to have the length observed on the ordinary training path.

![Optimizer memory effect under two step length policies](horizonlength.png)

Positive numbers mean that keeping the edited history saved loss in millinats per next piece. Brackets show paired intervals adjusted across 36 comparisons.

|Later lengths|Dot|Radial|
|---|---:|---:|
|Chosen by each optimizer|45.71 [33.40, 54.64]|45.76 [36.56, 56.01]|
|Matched to ordinary|−29.64 [−34.43, −25.85]|−28.63 [−34.30, −23.13]|
|Difference in effects|75.35 [63.67, 84.64]|74.40 [64.66, 83.81]|

All 24 start and order combinations agreed on each sign. The direction hypothesis failed with the opposite sign. The magnitude test passed. Changing later lengths also changes future gradients and directions. This experiment cannot establish that the schedule alone suffices or that radial has an advantage.

The endpoint averages 32 opened Reuters and BillSum windows, eight prefix lengths and three intervention times. We resampled six starts and four orders independently with 100,000 crossed draws. These intervals address fit variation on fixed data. The independent audit verified 48 receipts, 144 ordinary replays, 36,864 trajectory records and all 36 tests. The 24 L4 jobs consumed 1,287 GPU seconds. [Rules](STATS.md) · [Scores](tests.csv)

[Why identical gains can hide opposite slopes](proof/README.md)
