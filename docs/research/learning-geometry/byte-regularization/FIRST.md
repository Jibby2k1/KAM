# Can direct byte supervision improve a single forecast?

[Frozen plan](INITIAL.md) · [Gradient proof](MECHANISM.md) · [All metrics](result.json) · [Matched diagnostic](matched.log) · [Verification](verify.log)

![Training trajectories](learning.png)

Each model saw 16,384 FineWeb training windows once over 512 updates. Nine matched initializations for each architecture. Equal averages over FineWeb, C4, arXiv and PubMed, each with 3,072 previously opened windows. One new random prefix per window. M attaches spaces, S keeps them separate. Pool uses two passes. Losses in nats. ECE uses ten equal-width bins and top-byte confidence.

| Model | Target | S | M | Pool | M accuracy | M ECE | M within byte | Native S | Native M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dot | ordinary | 3.20411 | 2.88716 | 2.78848 | 0.25064 | 0.11388 | 2.67822 | 3.51604 | 3.66529 |
| dot | shuffled | 3.05862 | 2.82869 | 2.73811 | 0.25146 | 0.10078 | 2.61535 | 3.50840 | 3.65691 |
| dot | token | 2.89809 | 2.75354 | 2.67261 | 0.26017 | 0.09911 | 1.97416 | 3.52621 | 3.67657 |
| dot | byte | 2.90727 | 2.75126 | 2.67143 | 0.26225 | 0.09754 | 2.63378 | 3.52219 | 3.66876 |
| radial | ordinary | 3.20355 | 2.88871 | 2.78677 | 0.25168 | 0.11377 | 2.68645 | 3.51233 | 3.65946 |
| radial | shuffled | 3.05521 | 2.82814 | 2.73649 | 0.25246 | 0.10054 | 2.62081 | 3.50429 | 3.65126 |
| radial | token | 2.89881 | 2.75330 | 2.67149 | 0.26043 | 0.09992 | 1.97768 | 3.52218 | 3.67083 |
| radial | byte | 2.90110 | 2.75145 | 2.66937 | 0.26253 | 0.09817 | 2.63908 | 3.51856 | 3.66351 |

## Decision

- ordinary passed 8 of 8 checks. Mean across models and panels +0.136581.
- shuffled passed 8 of 8 checks. Mean across models and panels +0.077059.
- token passed 0 of 8 checks. Mean across models and panels +0.002064.
- costS passed 0 of 8 checks. Mean across models and panels +0.006194.
- costM passed 8 of 8 checks. Mean across models and panels +0.003758.

Positive is better for next-byte savings against ordinary, shuffled and token controls. Positive is worse for whole-window native costs. Each safety test requires a one-sided adjusted upper limit below +0.005. All 40 checks must pass. Uncertainty is conditional on nine paired starts and resamples whole groups within panel. No independent transfer assessment.

The native score predicts every valid next token in the original window. The within-byte score concerns the first independently segmented suffix token only. Appending the first unseen byte revised the prefix in 41.7% of S cases and 51.1% of M cases. All additional revisions came from ASCII space. The matched descriptive diagnostic groups by source, exact prefix length and exact next byte, weighting the two group means by their smaller count. The revision flag is unavailable at inference.


Only 24 of 40 checks passed. The first suffix token recovered almost the entire byte gain. The rolled labels unexpectedly improved average native log loss. The Web and science results went in opposite directions.
