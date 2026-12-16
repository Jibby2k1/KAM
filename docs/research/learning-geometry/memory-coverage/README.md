# Most windows lose a little, a few win enough to matter

A two-symbol memory made the mean prediction better while making roughly 60% of short text windows worse. The minority of winners more than offset those losses. The gain survives removing the windows that looked most repetitive **before** scoring.

![Window outcomes and the effect of discarding repetitive windows](concentration.png)

## Prospective checks

We reused the previously examined APNIC and DataCite panels, the three frozen Web decoders and their independently calibrated memory weights. Each example consists of 129 symbols. The decoder and its memory start fresh at symbol 65. The cache looks for earlier occurrences of the most recent pair, then mixes the observed continuation distribution into the decoder forecast. Scores below are millinats saved per retained target against plain decoding. Positive favors memory.

| Rank windows by repeated pairs in | Score | APNIC, 517 windows | DataCite, 288 windows |
|---|---|---:|---:|
| First 64 symbols, before the decoder starts | Final 64 targets | +34.62 [20.21, 50.27] | +39.93 [22.01, 62.97] |
| First 33 symbols visible to the decoder | Final 32 targets | +52.46 [31.35, 74.34] | +69.92 [38.48, 109.28] |

Within each publisher we removed the highest 10% rounded up. Each occurrence of a token pair after its first counts once. Selection uses only tokens preceding every scored target in the row. All four comparisons cleared two millinats in every start, with positive simultaneous lower bounds. Without trimming, the corresponding full-window gains were +39.68 and +38.92. Suffix-only gains before trimming were +61.84 and +66.05. Trimming 25% instead also left positive means in both checks.

The intervals use 30,000 paired publication-date draws over 44 and 31 dates, pooling targets and conditioning on fixed selection, three fits and calibration. Bonferroni adjustment covers the four primary comparisons. Related articles can make these intervals optimistic. Removing one archived family at a time left at least 28.53 millinats on APNIC and 34.79 on DataCite across the four primary checks. Only three family labels are available on APNIC.

## Where the average comes from

On APNIC 186 of 575 windows improved, 44 were unchanged and 345 worsened. On DataCite the counts were 101, 26 and 193 of 320. These comparisons average the three starts within each window. When the cache activates and fails to include the right symbol, the true probability shrinks by a factor near 0.508. The loss increase is about 0.68 nats. A hit on a symbol that the decoder assigned little probability can save far more.

The 10% of windows with the most actual cache activations contributed **73.5% and 59.2% of net savings**. Dropping them left +11.70 and +17.66 millinats per target. The gain on the remaining quarter-trimmed sample fell to +1.33 and +9.55, with intervals including zero. Selecting instead the best 10% by realized savings accounted for 94.2% and 84.2% of the net gain. Both rankings use the scored window retrospectively. Neither is available at its start.

The two-symbol cue alone still mattered. At each active position we checked whether the **last three symbols** had also appeared together with a visible continuation. The two-symbol predictor stayed unchanged. All numbers below are descriptive.

| Publisher | Cue history | Active predictions | Hits | Millinats saved per active prediction | Contribution per total target |
|---|---|---:|---:|---:|---:|
| APNIC | Three-symbol match | 1,196 | 377 | 689.33 | 22.40 |
| APNIC | Pair only | 1,403 | 841 | 453.06 | 17.27 |
| DataCite | Three-symbol match | 632 | 199 | 688.33 | 21.24 |
| DataCite | Pair only | 809 | 446 | 447.54 | 17.68 |

Longer visible matches yielded fewer hits as a fraction of activations yet more log-loss savings per activation. The identity above explains how that is possible. Hit rate alone omits how much probability the decoder already assigned to each hit. These are properties of a fixed external memory on two opened publishers. This study does not test a trained architecture improvement.

[Trimmed estimates](trims.csv) · [Activation decomposition](mechanism.csv) · [Aggregate checks](audit.log)

CSV units are nats. Prefix-based selectors are named prior and local. The other two selectors are retrospective. The analysis reproduced all original per-start gains within 0.000000001 nats. Independent enumeration verified active counts and match probabilities, replacing scored targets left the prospective rankings unchanged, and the contributions reconstruct the total.
