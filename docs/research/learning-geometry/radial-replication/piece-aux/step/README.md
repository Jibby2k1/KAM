# Does a helpful angle predict a helpful step?

The sign of the gradient cosine at the first block agreed with the measured effect of adding the auxiliary update in 70 of 108 comparisons on the current batch. Simply predicting harm every time would have scored 99. A linear approximation using the realized change in decoder parameters got 100 right. The following batch had 67 agreements for the cosine, 82 for always predicting harm and 100 for its own linear approximation. The second linear calculation requires the following batch gradient. It cannot forecast an unseen batch.

![Interface cosine and finite step effects](steps.png)

Each point is a fork from the same model and AdamW state. One update omits the auxiliary gradient to the decoder. The other retains it. A third comparison scales the latter change to the Euclidean length of the first. The fork lasts one step. Earlier auxiliary history stays in both branches. Over all observations the actual and native steps had mean cosine 0.9914 and mean length ratio 1.0016. The comparison includes clipping, weight decay and adaptive moments.

For a current decoder gradient g and parameter changes A and N, the first-order difference is g·(A−N). This uses the actual rounded parameters. The finite difference is the measured loss after A minus that after N. **Positive table values indicate harm**, in millinats per target. The chart flips the sign to show savings. Agreement columns compare the measured sign with the sign predicted by the interface cosine and by the parameter-space linear approximation respectively.

| Target | Step | Batch | Mean difference | Helped | Cosine agrees | Linear agrees |
|---|---|---|---:|---:|---:|---:|
| T | Actual | Current | +0.06431 | 7/36 | 18/36 | 31/36 |
| T | Actual | Following | +0.02313 | 12/36 | 23/36 | 33/36 |
| T | Equal length | Current | +0.18026 | 0/36 | 17/36 | 36/36 |
| T | Equal length | Following | +0.07071 | 5/36 | 20/36 | 33/36 |
| R | Actual | Current | +0.02931 | 2/36 | 23/36 | 33/36 |
| R | Actual | Following | +0.01605 | 8/36 | 19/36 | 32/36 |
| R | Equal length | Current | +0.04060 | 2/36 | 23/36 | 34/36 |
| R | Equal length | Following | +0.02317 | 7/36 | 20/36 | 34/36 |
| E | Actual | Current | +0.10597 | 0/36 | 29/36 | 36/36 |
| E | Actual | Following | +0.04366 | 6/36 | 25/36 | 35/36 |
| E | Equal length | Current | +0.23649 | 0/36 | 29/36 | 36/36 |
| E | Equal length | Following | +0.10032 | 4/36 | 25/36 | 32/36 |
| all | Actual | Current | +0.06653 | 9/108 | 70/108 | 100/108 |
| all | Actual | Following | +0.02761 | 26/108 | 67/108 | 100/108 |
| all | Equal length | Current | +0.15245 | 2/108 | 69/108 | 106/108 |
| all | Equal length | Following | +0.06473 | 16/108 | 65/108 | 99/108 |

T predicts timing, R a shuffled pattern and E a grouping of tokens. Equal weights across observations. Current and following batches agreed on direction in 89/108 actual and 94/108 equal-length comparisons. Scoring float32 logits with float32 cross entropy instead of float64 gave one tie on the following batch and no sign reversals. The sample consists of six repeated edits in each of 18 trajectories. These are dependent training observations. The next-token study separately measures longer-run performance.

## Verification

All 18 runs matched the training records through update 128, including parameter hashes at initialization, 32 and 128. The unchanged branch reproduced optimizer state and parameters exactly. The first replay stopped after 15 records when float32 rounding exceeded the length tolerance. After the [numerical amendment](PLAN.md) the largest relative discrepancy was 0.00000955, below 0.00001. All 15 earlier records matched on unchanged columns. The scale correction uses no losses.

[Observations](observations.csv) · [Summary by step and model](summary.csv) · [Implementation](run.py) · [Checks](analyze.py). The replay uses the parent directory's train.py and decoder.py and the original training arrays.
