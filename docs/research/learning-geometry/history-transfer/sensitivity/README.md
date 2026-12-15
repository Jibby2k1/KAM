# Is the apparent recovery an average of a few exceptional articles?

![Article-level results](articles.png)

The raw scale edit saved 27.101 millinats per target. The full raw change saved 27.915. Their ratio of means was 97.09% with a descriptive crossed interval of 91.23% to 103.59%. Values above 100% are possible because the remaining edit can hurt. This quantity measures loss recovery, not explained variance. The Fisher energy share was 15.68% [15.27%, 16.10%].

After averaging over all paired starts, queries and training objectives, the scale edit helped in all 100 articles and beat the isolated remaining change in all 100. Removing any single author or text component left the ratio between 96.01% and 98.00%. Even the most adverse change to article weights within ±50% of their original values retained a scale gain of at least 24.10 and an excess over half the full gain of 10.83 millinats. This follows directly from assigning the larger weights to the lowest 50 savings. These are in-panel sensitivity results.

The remaining change helped in 61 articles. Across all eight repetition thresholds leaving 30 or more articles on each side, its gain was bigger on the more repetitive side. However, the estimated slope per 10 percentage points of repeated targets was +2.54 [−0.89, +5.95] millinats. Four Bonferroni-adjusted exploratory slope intervals used 50,000 paired start and component draws. This leaves variation with repetition unresolved. The full calibrated conditional gain was positive in 96 articles. Separately calibrated scale recovery is a different question.

Intervals for the pooled ratios use 50,000 crossed paired draws of 16 starts and 82 components, retaining the articles in every sampled component. The slope family covers raw full, scale, remainder and calibrated full conditional savings. All observations concern the same previously analyzed 100 prefixes.
