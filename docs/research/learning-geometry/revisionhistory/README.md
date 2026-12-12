# When did forecast history help?

**Knowing whether earlier forecasts missed high or low helped on large revisions.** On ordinary revisions, even the stronger of the two original readers scored worse than assigning each forecaster a 50% chance. We found no reliable advantage from knowing who won the most recent comparison.

We asked which of two revised forecasts of US state and local government spending growth came closer to the third official estimate. Both readers used a GRU to summarize twelve quarters of past errors. The direct reader predicted from that state and current inputs. Its competitor used a learned gate to blend capped and uncapped revision updates. A shock means the larger absolute revision reached the training fold’s 80th percentile.

## What changed the predictions?

On 1,810 ordinary pairs across 28 quarters, the direct reader beat the gate by **0.03810 [0.00597, 0.07491]** nats per pair. Their losses were 0.74207 and 0.78017, against 0.69315 for equal odds. On 716 shock pairs across 24 quarters, both beat that reference at 0.50294 and 0.55621.

Training the history encoder instead of freezing it widened the ordinary gap by 0.03907 [0.01373, 0.07345] more with varying histories than with identical inputs. Resetting the trained direct reader’s state hurt, but shifting histories back a year had no clear cost. A reset can disrupt a useful constant offset even if history carries no predictive information.

On 449 eligible shocks, giving each forecaster their own recent error deviations instead of the pair average saved 0.00841 [−0.00215, 0.01917]. A stricter test exchanged actual records at two past dates where the forecasters had traded places as winner. On 99 matched shocks, the reader using only historical error magnitudes and presence saved 0.00318 [−0.00118, 0.00728] from the correct assignment. Following the recent winner scored 55.9% [43.0%, 67.6%].

## Which historical feature helped?

Tighter matching dropped three quarters containing five matched shocks. Losing those dates accounted for 77.5% of the observed decline in the full reader’s swap advantage when dates were removed first. We excluded those three dates as forecast targets and measured a different quantity. How much did adding the **direction of past revised errors** to their magnitudes improve predictions on the actual histories? We averaged paired refits over all six orders of adding direction, prior signed error and improvement in absolute error.

| Retained sample | Pairs | Quarters | Loss saved in nats per pair, paired 95% interval |
|---|---:|---:|---:|
| All shocks | 684 | 21 | +0.00948 [0.00085, 0.01866] |
| Matched shocks | 94 | 15 | +0.02191 [0.00518, 0.03978] |
| Unmatched shocks | 590 | 21 | +0.00766 [−0.00035, 0.01678] |
| Ordinary revisions | 1,543 | 25 | −0.00428 [−0.01530, 0.00432] |

Restricting unmatched shocks to the same 15 quarters left 511 pairs. The matched advantage was 0.01443 [0.00025, 0.03185]. Requiring a shared forecaster narrowed it to 0.01054 [−0.00394, 0.02653]. Randomly hiding historical records during training saved −0.00241 [−0.00734, 0.00253] for the full reader on all 590 unmatched shocks. **Neither broader transfer nor an explanation based on history coverage was established.**

## How to read the evidence

These are exploratory follow-ups on one previously examined panel of 56 respondents. Each of four folds held out its scored respondents. Five seeds were averaged before weighting pairs within each quarter and observed quarters equally. Multiple exchanges were averaged within pair. Intervals use 20,000 paired circular resamples of four consecutive observed quarters, conditional on those seeds. Shared dates and respondents limit precision. The recorded calendar and three-quarter lag were checked. Individual response publication times remain unverified.

[39 checked estimates](evidence.json) · [Philadelphia Fed survey forecasts](https://www.philadelphiafed.org/surveys-and-data/rslgov) · [Official estimate vintages](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rgsl) · [Survey calendar](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt)
