# Historical method reliability misses on later HFC questions

On 190 questions in 175 reviewed title-derived families, a preseason-selected rule based on past reliability gives 0.43600 log loss, against 0.43231 for equal-site pooling and 0.43177 for matched shuffled history. Lower is better. Both paired intervals rule out the registered practical improvement. The result concerns team methods on three forecasting sites.

| Pool | Log loss, nats per question | Brier score |
| --- | ---: | ---: |
| Equal method | 0.43281 | 0.13834 |
| Equal site | 0.43231 | 0.13878 |
| Past reliability weights within sites | 0.43600 | 0.13995 |
| Same weights with histories shuffled within site and participation strata | 0.43177 | 0.13863 |

The family-paired simultaneous gain intervals are [−0.00907, +0.00047] nats versus equal-site and [−0.01008, +0.00029] versus shuffled histories. The advancement rule requires at least +0.005 nats against both controls, with both lower bounds positive. Leaving any one site out keeps both point estimates negative. [Aggregate results and checksums](held-summary.json) · [Interval chart](https://www.raulv.dev/KAM/forecast-history-transfer.html)

All arms use the same day-14 forecasts. The rule weights methods within sites by an exponential of their time-causal, shrunk, other-site-relative Brier skill. Strength and shrinkage were chosen on preseason questions before evaluating the later round. Prior outcomes contribute only after platform publication, and histories omit the current question family and topic. The holdout used separated question groups based on titles and reviewed template links. The grouping may still miss semantic relatives. Question families, rather than methods or submissions, are the resampling units. [HFC dataset and codebook](https://doi.org/10.7910/DVN/S0K6TV)

An outcome-aware selector reaches a 0.30425-nat gain over equal-site on the same inventory. It keeps each site's weight equal and picks its most favorable forecast after seeing the outcome. This measures the opportunity for selection and provides no target-blind deployment rule.
