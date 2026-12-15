# Local memory lost to the frozen specialist on familiar panels

How much should the continuation model learn from the passage itself? We reset its memory every 150 predictions and started with equal prior weight on the training count rule and an online rule with separate counts at the start and inside runs. The two predictions are blended using their relative likelihood on the observed prefix. This can lose at most one bit per window against either component. In all four previously opened panels, the adaptive mixture cost more than always using training counts.

| Panel | Extra millinats per token | Adjusted 95% interval |
|---|---:|---:|
| Europe PMC | 0.67 | 0.42 to 0.81 |
| Kubernetes | 0.79 | 0.51 to 1.08 |
| Reuters | 2.64 | 2.56 to 2.71 |
| BillSum | 3.47 | 1.66 to 4.39 |

On BillSum, separate local counts alone cost 63.72 millinats compared with training counts. Of that, 49.91 came after the first space in a run. Sharing the local counts between phases reduced this cost by 3.93 millinats. This is below the predeclared magnitude threshold of five. Among 446 windows reaching ten eligible decisions the mean local weight at that point was 11.8%. The subset contributing to each decision index changes with run lengths.

These are deterministic differences shared by every decoder using the same conditional distribution for the remaining tokens. Each difference is averaged across all targets, including those outside runs. The adjusted intervals resample source groups or windows, with 16 comparisons and 50,000 draws. The three panels without repeats cannot show whether learning the phase helps on repeated tokens.
