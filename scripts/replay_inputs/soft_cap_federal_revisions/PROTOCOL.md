# Dev-tuned soft signed cap on fresh federal-spending revisions

Use two successive Survey of Professional Forecasters quotes for the new target of real federal government consumption and gross investment growth. Score which revised forecast is closer to the BEA third estimate. Inherit the same 1996–2012 train, 2013–2017 development, 2018–2026 nominal test window, four ID folds, vintage checks, historical-audit embargo, and target/quote eligibility from the prior signed-cap studies. This target is fresh, with calendar and possible respondent overlap across the survey studies. No fitted weights or target values from earlier variables enter.

Compare direct GRU, uncapped signed, one-point fixed cap, always-adaptive cap, and dev-selected hard and soft gates. The adaptive cap C stays the original bounded square-root volatility-to-disagreement ratio, anchored to one annualized growth point. The soft gate applies the pair-shared mixing fraction

```text
a = sigmoid([log(max(r, 0.001)/t) + 0.5*(log(1+D/D0) - log(1+V/V0))] / temperature)
effective signed input = raw signed input + a * (clipped signed input - raw signed input)
```

Here r is the larger observable absolute revision, t is the fold-specific candidate threshold, V is older realized volatility, and D is current forecast disagreement. V0 and D0 use training-quarter medians. The expression operates in the signed readout, at the same coefficient and free path. Larger revisions and higher disagreement increase the capped fraction, while higher prior volatility lowers it at fixed revision size and disagreement. All arms receive both regime features in the same trunk. Routing adds no model parameters.

Train four soft candidates at thresholds drawn from training percentiles 75 and 95 and temperatures 0.25 and 0.75. Separately train four hard candidates at percentiles 60, 75, 85, and 95, with binary routing based on r alone as in the earlier study. Select within each family by the lowest seed-averaged quarter-weighted development log loss at update 256. Resolve exact ties by candidate name. Lock both winners and all fit hashes before evaluating the holdout. Match five seeds, four folds, 1,182 weights, 24,576 samples per fit, optimizer and saved ages 0, 16, 64, 128 and 256.

Use the shared training 80th-percentile rule to define the shock slice, with the remaining cases ordinary. On shocks, the primary paired contrasts are soft versus hard and soft versus always-adaptive. A practical improvement requires at least 0.01 nats and a positive lower bound from the paired 95% four-observed-quarter interval. Use a 0.01-nat preservation margin versus uncapped on ordinary revisions. Report all controls, Brier, accuracy, mean confidence minus accuracy, reliability bins, confidence on incorrect decisions, and routing strength. Report forced always-cap, forced bypass, and hardening the soft fraction at 0.5 for the same frozen soft weights, as separate descriptive diagnostics.
