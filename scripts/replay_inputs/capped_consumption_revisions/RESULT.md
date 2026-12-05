# Training a capped signed gate on fresh consumption revisions

A cap reduced the signed gate’s losses on the largest forecast shocks. Across the full large-revision panel, neither paired comparison cleared the registered improvement criterion. With the two 2020 shock quarters excluded, the uncapped gate had the lowest point estimate. [Calibration and training figure](../../../docs/demo/media/capped-consumption-calibration.png)

## Frozen comparison

The target is revised real personal consumption expenditures growth. Each paired example uses next-quarter and current-quarter survey forecasts, and the target is which revised forecast ended up closer to the BEA third estimate. The split omits each test fold’s anonymous IDs from its fit and puts held target quarters after training and development. The cap was chosen on the earlier real GDP study. Consumption forecasts and release values are new to this experiment. The panels share a survey and some participants and macroeconomic regimes. The test is retrospective because historical public availability of individual responses remains unverified. [Individual consumption forecasts](https://www.philadelphiafed.org/surveys-and-data/rconsum) · [Official-release archive](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rcon) · [GDP cap rationale](../native_gdp_source_trust/FROZEN_RESULT.md)

The three 1,150-parameter readers start from the same random weights and zero heads in each of five paired seeds and four folds, for 60 from-scratch fits. Every arm sees the same 24,576 sampled examples per fit. The cap limits the signed term’s input to one annualized growth-rate point from the first update. The complete revision remains available to the shared trunk. The test uses update 256, with no tuning on the consumption holdout. [Protocol](PROTOCOL.md) · [Split and source hashes](source-receipt.json)

## Held predictive performance

| Cases | Capped signed | Uncapped signed | Matched GRU |
| --- | ---: | ---: | ---: |
| Large revisions | 0.72875 | 0.86233 | 0.73730 |
| All pairs | 0.73569 | 0.87645 | 0.73936 |
| Revisions below two points | 0.72848 | 0.73581 | 0.73641 |
| Large revisions outside 2020 Q2–Q3 | 0.71982 | 0.69263 | 0.73248 |
| 2020 Q2–Q3 | 0.83150 | 2.81381 | 0.79274 |

Lower log loss is better. The all-pair panel contains **2,563 pairs across 28 quarters and 58 IDs**. The primary large-revision stratum contains **1,051 pairs across 25 quarters** with at least one absolute revision of two annualized growth-rate points or more. The capped gate gains **0.13358 [−0.05586, +0.45868] nats per pair** against the uncapped gate and **0.00854 [−0.00316, +0.02206]** against the GRU. Both comparisons use paired four-observed-quarter blocks over seed-averaged effects. The cap beats the uncapped arm in all five seed-level point estimates. The uncertainty across quarters is much wider. The descriptive large-revision contrast outside 2020 Q2–Q3 is **−0.02718 [−0.06511, +0.00741]** against the uncapped model. The two-shock row is descriptive.

On large revisions, Brier scores are **0.26316** capped, **0.27199** uncapped, and **0.26637** GRU. Accuracies are **51.76%, 53.22%, and 50.12%**, respectively. The held log losses at the final checkpoint all exceed the initial **0.69315** from a constant 50/50 forecast on this slice.

## Calibration while training

The loss curves diverge by update 64. At the final checkpoint the large-revision gap between mean confidence and accuracy is **14.93 points** for the cap, **15.14** for the uncapped gate, and **16.35** for the GRU. The cap cuts average confidence on errors from **66.42% to 64.44%** across large revisions. During the two shock quarters this changes from **90.26% to 71.89%**, close to the GRU’s **69.50%**. The cap moderates the extreme errors and all three models remain overconfident on the broad large-revision slice. The figure shows calibration at each saved age and final reliability bins, with point size indicating quarter-weighted bin occupancy. [All checkpoint and stratum results](summary.json)

## Reproduction

Use Python 3.11 or later, NumPy, PyTorch and Matplotlib. Download the pinned publisher files under the local names used in [prepare.py](prepare.py), then run from this directory. The annual archive can change, so check the source hashes. Raw forecast rows and weights are outside the public package.

| Local basename | Source |
| --- | --- |
| `individual_rconsum.xlsx` | [Individual responses](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Individual_RCONSUM.xlsx?hash=01C5D8CA4F194C22CA8A99AF258DFD03&sc_lang=en) |
| `first_second_third_rcon.xlsx` | [First, second and third releases](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/rcon_first_second_third.xlsx?hash=6F8BE97B1777554826167F1F26608A2E&sc_lang=en) |
| `release_dates.txt` | [Survey deadlines and dates](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt) |

```sh
bash replay.sh /absolute/path/to/pinned/source /absolute/path/to/replay
shasum -a 256 -c ANALYSIS.sha256
PYTHONPATH=../native_gdp_source_trust python -BWerror analyze.py \
  /absolute/path/to/replay/tapes /absolute/path/to/replay/models /tmp/cap-summary.json /tmp/cap-receipts.json
python -BWerror plot.py /tmp/cap-summary.json /tmp/capped-consumption.png
```

The fit loop uses local CPUs. The held stage verifies fit and checkpoint hashes and checks that swapping candidates negates every forecast logit. [Execution manifest](EXECUTION.sha256) · [Fit receipts](receipts.json)
