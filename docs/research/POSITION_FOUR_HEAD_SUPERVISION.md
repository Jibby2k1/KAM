# Can position diversity and four-head supervision preserve the answer score?

Varying training positions recovered shifted route hits, and reducing the supervised head count improved 2Wiki accuracy over all-head supervision. Cross these changes while holding the protected reader and inference budget fixed. [Position diversity](DIRECT_ROUTE_POSITION_TRAINING.md#matched-hpg-results) · [Head count](HEAD_BUDGET_ROUTE_SUPERVISION.md#matched-hpg-results)

Train the same three seeds with the same 128 HotpotQA pairs, PG-19 exposure, Flash teacher, learning-rate schedule, optimizer, and 0.25 endpoint term. Reuse the fixed position-diverse placement per question and seed. Add the best four heads' auxiliary losses at weight 0.1 or 0.01 in the same three layers. Lock both three-step pilots before full fitting. Audit equal initialization, evidence and language exposures, placement map, and teacher receipts against the existing varied-position endpoint-only fit.

Evaluate the two new recipes with Flash and protected attention on the locked 64-question native MuSiQue position panel at 8K and the existing intact 2Wiki and PG-19 fixtures at 4K and 8K. The primary recipe is weight 0.1 and the primary condition is the 1,536-token MuSiQue shift under protected inference. Require a lower paired 95% coverage bound above −10 points against the varied all-head 0.1 fit, and a lower paired endpoint accuracy bound above −5 points against varied endpoint-only. Report the two decisions separately. Compare the high recipe with the same-dose fixed-position four-head checkpoint on intact 2Wiki for the position-by-head-count factorial. The low dose remains a predeclared secondary recipe. These panels were already used to diagnose related fits. A favorable result warrants confirmation before choosing a general routing policy.

## Matched HPG results

Both pilots and six fits completed. Each fit matched the original varied endpoint control on initial weights, placement, exposure and optimization schedule. Intervals resample question families with all three paired seeds retained.

| Training objective | 8K far native bridge hits | 8K far native protected accuracy | 8K far native Flash accuracy | Intact 2Wiki protected 4K / 8K | Protected PG-19 PPL 4K / 8K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Varied endpoint | 7.21% | 55.21% | 55.21% | 58.59% / 52.08% | 11.8474 / 11.9143 |
| Varied all heads, 0.1 | 63.04% | 43.23% | 43.75% | 50.00% / 41.41% | 11.8660 / 11.9537 |
| Varied best four, 0.1 | 32.73% | 54.17% | 59.90% | 70.31% / 47.40% | 11.8905 / 11.9695 |
| Varied best four, 0.01 | 10.10% | 54.17% | 67.19% | 63.54% / 52.08% | 11.8585 / 11.9370 |

The high dose missed both primary gates. Bridge coverage changed by −30.31 points [−31.63, −28.93] against varied all-head supervision. Protected endpoint accuracy changed by −1.04 points [−8.33, +6.90] against varied endpoint, with seed deltas +3.12, −15.62 and +9.38. The secondary low dose produced +11.98 points [+5.88, +17.95] under Flash at the far placement, with one seed declining. Under protected inference, the low dose left accuracy at the same 54.17% as the high dose on this panel.

The matched position-by-head-count accuracy interaction was +8.33 points [+1.04, +15.89] at 4K protected and −3.12 [−10.94, +4.95] at 8K protected on intact 2Wiki. The contrast subtracts the fixed-position four-head effect from the corresponding varied-position effect at weight 0.1. The benefit of the combined change was length dependent on this reused panel. [Paired summary](../../results/general_benchmarks_evidence_loss/position-head-summary.json) · [Hashed run outcomes](../../results/general_benchmarks_evidence_loss/position-head-outcomes.json.gz)
