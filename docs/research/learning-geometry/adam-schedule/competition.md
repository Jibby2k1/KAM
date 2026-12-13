# Better ranks lost to stronger competitors on manuals

**The development temperature failed to rescue either model on manuals.** The relative penalty shrank, but calibration worsened absolute mean perplexity in all eight model and source cells. Dot on manuals illustrates the difference. Ordinary perplexity rose from 814 to 923 and edited perplexity rose from 876 to 975. Each scalar was selected on 1,024 disjoint Reuters and BillSum windows. The smaller relative penalty reflects greater deterioration in the ordinary control.

![Rank, tail and competition contributions and net loss intervals](competition.png)

## Where did the probability go?

Let r be the observed token’s rank, p its probability and M the probability mass of the first r tokens. We can write loss as log r + (−log M) + log(M/(rp)). The second term measures the penalty for probability below the leading set. The third compares the average probability among those leading tokens with the observed token’s probability. We computed these quantities per target before averaging.

|Source and scorer|Rank|Tail|Competition|Raw net|Calibrated net with adjusted interval|
|---|---:|---:|---:|---:|---:|
|Manuals dot|27.85|38.26|−138.52|−72.41|−54.49 [−83.59, −30.54]|
|Manuals radial|31.39|40.83|−146.53|−74.31|−51.17 [−78.98, −28.42]|
|Projects dot|82.35|43.44|−50.31|75.48|82.08 [71.64, 91.20]|
|Projects radial|82.46|48.04|−56.29|74.21|82.44 [73.89, 91.14]|

Units are millinats saved per token versus ordinary training at the same age. The first three columns sum to the raw net up to rounding. They are an exact accounting identity. The leading set depends on the observed target and changes across models. The data cannot identify a particular rival token or a causal mechanism from these averages.

## What transferred?

The two-source loss gap persisted after calibration. It fell from 147.89 to 136.56 millinats for dot and from 148.51 to 133.61 for radial. Neither rescue nor halving passed. On the original scale the gap between mean confidence and top-one accuracy increased by 0.95 and 0.97 percentage points on manuals. This signed statistic alone cannot establish conditional calibration.

The study reuses 256 software manuals and 256 project descriptions with 150 targets each, 31 updates after each of three interventions. Six starts crossed with four orders. The audit checked all 48 original trajectories, 288 development fits, 1,728 cross-scale records and [62 adjusted comparisons](competition.csv). The intervals resample starts, orders and manuals or 133 project calls in 100,000 paired draws. The archived diagnostics cannot independently refit the temperatures without logits. Absolute changes in [perplexity](breakdown.csv) are descriptive. The 24 jobs used 2,137 L4 seconds.
