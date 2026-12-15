# When two forecasts help each other

A small decoder reads a passage ending in punctuation. Find other passages in its training set with the same final four pieces. Should we trust the original forecast, borrow one from another passage, or combine them?

**An individual partner was worse on average on every sample. Averaging helped on federal bills. The technical report result was inconclusive.** The two attention models behaved similarly.

![Individual partners, pooled partners and a half mixture](averaging.png)

## A worked example

Suppose the next piece is the same in two passages. One forecast assigns it probability 0.10 and the other 0.40. Swapping the forecasts leaves their total log loss unchanged. Their average gives each passage 0.25. The geometric mean of the two original probabilities is 0.20. Averaging saves log(0.25 / 0.20), or 0.223 nats per prediction. This can happen even when neither context helps distinguish the outcomes.

For any positive probabilities p and q on the realized piece, define the original forecast’s advantage over the partner as log(p/q). Its advantage over the average is log(2p/(p+q)). Twice the second quantity is at most the first because (p+q)² ≥ 4pq. Equality requires p = q. [Lean proof](Mixture.lean) · [Axiom audit](Mixture.log). This bound concerns log loss. It cannot guarantee that any particular mixture beats the original.

## From a diagnostic to a training-only rule

We first exchanged forecasts between different documents in previously examined evaluation samples. Finding two passages with identical final eight pieces but differing next pieces was rare. Even 387 federal bill pairs involved only 15 distinct suffixes. At four pieces the secondary technical report comparison had 66 suffixes, but neither model reliably preferred its own context to a partner. After dropping the outcome filters, the half mixture had lower mean loss in all 14 available model, source and length combinations. The pairs share documents. This exploratory comparison motivated a separate test.

For that test the only eligible partners came from the 4,096 pretraining windows. The same frozen model read each 56-piece prefix. We averaged up to eight predictions from distinct training documents sharing four final pieces, then gave this average and the original prediction equal weight. No next-token labels entered partner selection. A control used the same number of other documents matching only the last piece and differing on the four-piece suffix. A second control blended with a prediction from the four pieces alone, which also resets position. Misses keep the original forecast.

## What transferred?

Savings below are millinats per eligible event relative to the original model, including zero for missed matches. Events require a pure ASCII punctuation run of one to seven pieces with visible onset and at least 56 pieces of history including the current piece. Scores cover continuations and exits. These are selected positions, so they do not measure overall language model perplexity.

| Sample | Matched / eligible | Dot | Spline |
|---|---:|---:|---:|
| BillSum federal test | 471 / 798 | +15.56 | +15.22 |
| PNNL technical reports | 173 / 2,031 | +3.73 | +3.77 |
| Europe PMC | 47 / 777 | −0.73 | −0.78 |
| Kubernetes | 2 / 139 | −1.94 | −2.04 |

Technical reports were the primary test. For dot, the adjusted interval versus the original was [−0.99, +9.76]. For spline it was [−1.07, +10.07]. Against the last-piece control the corresponding savings were +23.63 [15.74, 33.31] and +23.69 [15.73, 33.54]. All starts favored matching four pieces over either reference. The control itself hurt prediction. The requirement to improve reliably over both references failed. Other samples are descriptive.

### Did retrieval find a better expert?

On bills, randomly choosing one of the matching forecasts would cost 13.38 millinats on average with dot. Pooling all selected partners saved 3.21. Blending that pool with the original saved 15.56. On reports the corresponding numbers were −1.93, +0.36 and +3.73. These results support checking how much the forecasts disagree before attributing a gain to the quality of the retrieved example.

Let p be the original probability of the observed piece and q the mean of partner probabilities. The log gain of the half mixture over p equals half the log gain of q over p plus log((p+q)/(2√(pq))). The last term is nonnegative. It contributed 13.95 millinats on bills and 3.55 on reports for dot. These are retrospective calculations using observed outcomes. They do not provide an inference-time gate.

## Scope and checks

Three paired starts, [standard training](../relative-step/), previously opened panels. All four evaluation samples were checked against the training windows for 32-piece overlap. Three reports with previously recorded 16-piece contacts were excluded. Of 1,024 reports, 728 title families supplied eligible events, 146 with matches. We resampled the eligible families and starts independently with pairing preserved across comparisons, using 20,000 draws with .025/4 tails. Limited starts, dependence across templates, the exploratory choice of method and reuse of panels limit generalization. Retrieval and storage add cost. No efficiency or deployment claim follows.

A full vocabulary replay recovered every covered log gain within 1e−5 nats. [Per-start scores](scores.csv) include loss, accuracy, Brier and 15-bin calibration error. [Primary comparisons](tests.csv) and [mixture contributions](components.csv) use nats. D denotes dot and I learned query splines. In the contribution file, individual is half the single-partner advantage and diversity is half the gain of pooling over choosing one partner. Their sum plus blend equals total. [Check the calculations](check.py).
