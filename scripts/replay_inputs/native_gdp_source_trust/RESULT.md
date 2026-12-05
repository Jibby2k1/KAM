# Does learned source trust transfer to real GDP revisions?

Two consecutive surveys give genuinely revised growth forecasts from the same anonymous sources. Comparing competing forecasts on later quarters, earlier source track records moved the trained models’ predictions without improving held log loss in either architecture. The signed-product gate scored worse than the matched GRU. The largest gaps came from the 2020 contraction and rebound. This tests transfer to a natural forecast-revision task with a dated official target. [Held learning and intervention figure](../../../docs/demo/media/real-revision-trust.png)

## What was visible

Take one responder’s forecast for next quarter from the earlier survey and its nowcast for the same target from the next survey. To compute the growth estimates, use adjacent quarterly levels from each forecast’s own survey vintage and annualize the ratio. Given two competing updated quotes, choose the quote closer to the Bureau of Economic Analysis third estimate of annualized quarterly real GDP growth. The secondary score uses the advance estimate when available. There is a simple exact grading rule. With `a > b`, forecast `a` is closer precisely when the realized growth is above `(a+b)/2`. This separates the forecasting problem from the proof of the decision rule. [Individual GDP forecasts](https://www.philadelphiafed.org/surveys-and-data/rgdp) · [Archived first, second, and third estimates](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/first-second-third) · [BEA release methodology](https://www.bea.gov/news/gdp-release-additional-information)

Four cross-fitted models hold out entire anonymous ID groups. Training and development precede all test targets. The held panel has **3,342 pairs, 63 distinct IDs, and 28 target quarters** from 2018 Q1 to 2025 Q2, with affected survey vintages excluded. The source label is an anonymous survey ID, which can follow a panelist or an institution. For held IDs, past forecast errors enter only as evaluation inputs. Each historical target used in that record precedes the current target by at least three quarters. Models see neither identities nor absolute dates. The comparison uses retrospective access to anonymous survey rows. The calendar gives survey deadlines and release dates. Historical public visibility of individual rows remains unverified. [Respondent ID caveats](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/spf-caveats.pdf) · [Protocol](PROTOCOL.md) · [Split and source receipt](source-receipt.json)

Each fold’s training and validation use ID groups outside its held group. Pairs sharing target quarters are dependent. The consensus uses only the sources in the relevant role and fold, so the held consensus generally summarizes fewer forecasts. Each quarter receives equal evaluation weight, and intervals resample the ordered observed quarters in four-observation blocks. Seeds use the same held examples. Seed uncertainty conditional on those examples is recorded separately.

## Does provenance help a predictive reference?

Both references fit historical outcomes before evaluating held quarters. The registered logistic reference selects regularization on development. It gets the current and earlier quotes, consensus, and counts of available historical checks. Its provenance version also gets the actual errors of those checks. The empirical reference calculates the winning probability exactly within a fitted historical forecast-error distribution. A provenance version shrinks scores using the sources’ bias and average error. This secondary analysis followed the unusually large held logistic losses. Its prediction law is fitted, and a true natural-data Bayes oracle is unavailable.

| Predictive reference | Error values masked | Earlier source errors visible | Gain from provenance, nats | 95% quarter-block interval |
| --- | ---: | ---: | ---: | ---: |
| Registered logistic | 1.06101 | 1.23921 | −0.17819 | [−0.49944, +0.11709] |
| Empirical forecast distribution | 0.67093 | 0.67149 | −0.00056 | [−0.00193, +0.00057] |

Lower log loss is better. The registered reference scored worse than the 0.69315 chance predictor under the time shift. The empirical probability model beat chance, while its audit-aware variant gave almost the same score. Development also did not favor the extra information in either reference. [Registered receipts](reference-dev.json) · [Held reference](reference-held.json) · [Empirical sensitivity protocol](ROBUST_REFERENCE.md) · [Empirical held results](empirical.json)

## Matched recurrent readers

Each model has **1,150 trainable parameters**, the same initialization, sampling schedule and **24,576** sampled pair targets per fit. There are **five paired seeds** in each of four ID folds and four arms. Both use the same GRU to encode dated source histories. The signed arm multiplies a bounded output coefficient by the signed magnitude of each revision toward its quote. The direct arm adds its corresponding bounded output without this multiplication. Both also retain a free readout. Each model has a matched data variant with the historical error values set to zero and the availability masks preserved.

| Learner | Held log loss | Brier | Accuracy |
| --- | ---: | ---: | ---: |
| Matched GRU, errors masked | 0.67359 | 0.23966 | 62.35% |
| Matched GRU, actual errors | 0.67470 | 0.24023 | 59.93% |
| Signed gate, errors masked | 0.77428 | 0.25327 | 60.91% |
| Signed gate, actual errors | 0.78709 | 0.25948 | 59.06% |

With source histories visible, the signed gate trails the GRU by **0.11240 nats per pair**, with a 95% quarter-block interval of **[0.00831, 0.27856]** for the GRU’s advantage. The GRU advantage was positive in all five seeds. Removing the two largest-loss quarters, 2020 Q2 and Q3, leaves a descriptive **0.02867 nats** advantage across the remaining 26 quarters. Using the advance estimate as the target gives **0.67338** for the GRU and **0.77994** for the signed gate. The historical errors change log loss by **−0.00111 [−0.01448, +0.01057]** in the GRU and **−0.01281 [−0.04645, +0.01179]** in the signed gate, expressed as a gain over the corresponding error-masked fit. Both miss the registered provenance-transfer threshold. [Full checkpoint results and paired uncertainty](summary.json)

## What the models used

On **887 pairs** with identical nonempty audit availability, exchange the two sources’ audited error records while holding current forecasts and weights fixed. The mean absolute probability move is **4.78 percentage points** in the GRU and **4.19** in the signed gate. Both tend to favor a source with substantially lower past error when it gets its own record back. Exchanging only the signed coefficient moves predictions **1.32 points**, so the free readout participates in the response. These interventions demonstrate sensitivity to provenance. Restoring the true records does not reliably lower factual loss. The matched-swap losses rise **0.00694 [−0.00516, +0.01804]** in the GRU and fall **0.00487 [−0.02444, +0.01230]** in the signed gate. The removal of the signed term reduces average loss, with wide quarter-block uncertainty. These results leave open transfer under another observation law or a target with stronger predictive value for historical source errors.

Lean checks the midpoint decision for squared error, which has the same ordering as absolute error, and the bound on the magnitude of the signed term. The fit may use the histories through other paths. [Midpoint and bound proof](Midpoint.lean) · [Lean verification](lean-verification.txt)

## Reproduction

The raw workbooks stay with their provider. Acquire the three publisher files with the basenames below and check the SHA-256 values in [data.py](data.py). The replay verifies the source pins, independently reconstructs folds and labels, fits all 80 readers, checks checkpoint lineage, and renders the figure on CPU.

| Local basename | Publisher file |
| --- | --- |
| `individual_rgdp.xlsx` | [Individual GDP forecasts](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RGDP.xlsx?hash=5D704094EC8A5F6A1E12D87808753982&sc_lang=en) |
| `first_second_third_rgdp.xlsx` | [Historical GDP release estimates](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/routput_first_second_third.xlsx?hash=AB8BB59BBBF6840DE1448851E90D7A80&sc_lang=en) |
| `release_dates.txt` | [Survey deadlines and dates](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/pinned/files /absolute/path/to/outputs
```

The replay requires Python 3.11 or later, NumPy, PyTorch, and Matplotlib. Publisher links can point to new revisions. A changed file requires a new source capture. The package releases aggregates and hashes, without row-level data or weights. [Fit receipts](receipts.json) · [Primary source seal](PRE_HELD.sha256) · [Sensitivity seal](SENSITIVITY.sha256)
