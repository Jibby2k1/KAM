# Even-component amplitude changes when binding is acquired

The amplitude experiment cleared both registered acquisition criteria with both factors in the query. Doubling SiLU's even component raised held learning-curve area by **10.88 percentage points**, with a simultaneous 95% paired-seed interval of **[8.52, 13.23]**. The ordinary quadratic head led its half-amplitude counterpart by **5.60 points [3.24, 7.95]**. Each difference was positive in all twelve paired fits. The area averages strict quartet accuracy over log₂ training updates 1–256. [Frozen protocol](GAIN_PROTOCOL.md) · [Full per-age receipt](gain-results.safe.json)

![Signed amplitude effects with paired intervals and the four colocated acquisition curves](../../../docs/demo/media/query-curvature-amplitude.png)

[Figure PDF](../../../docs/demo/media/query-curvature-amplitude.pdf) · [Plotting code](plot_gain.py)

| Held log-update accuracy-area contrast | Both factors in query | One factor in query, one in key | Colocated minus split |
| --- | ---: | ---: | ---: |
| Doubled SiLU minus ordinary SiLU | +10.88 [8.52, 13.23] | −4.37 [−7.45, −2.41] | +15.24 [11.65, 20.00] |
| Ordinary quadratic minus half amplitude | +5.60 [3.24, 7.95] | −0.85 [−1.37, −0.48] | +6.45 [5.47, 7.48] |

The colocated intervals are simultaneous across the two registered primary contrasts. Split and colocated-minus-split intervals are pointwise. The same 20,000 bootstrap draws resample the paired fit seeds. In the colocated development condition, doubled SiLU reached the sustained 90% threshold earlier in seven pairs and tied in five. One of the seven ordinary SiLU fits was censored at update 256. Ordinary quadratic crossed earlier in two pairs and tied in ten. The earliest observations met the threshold for two consecutive stored ages. [Per-seed thresholds and contrasts](gain-results.safe.json)

| Placement and query head | Held strict at update 256 | Held mean gold margin | Double-nuisance strict at update 256 | Double-nuisance mean gold margin |
| --- | ---: | ---: | ---: | ---: |
| Colocated ordinary SiLU | 2,230 / 2,304 | 5.50 | 2,116 / 2,304 | 5.29 |
| Colocated doubled SiLU | 2,278 / 2,304 | 8.69 | 2,164 / 2,304 | 8.31 |
| Colocated ordinary quadratic | 2,290 / 2,304 | 11.28 | 2,130 / 2,304 | 11.28 |
| Colocated half quadratic | 2,291 / 2,304 | 8.74 | 2,116 / 2,304 | 8.74 |
| Split ordinary SiLU | 2,304 / 2,304 | 8.57 | 2,256 / 2,304 | 8.52 |
| Split doubled SiLU | 2,301 / 2,304 | 8.12 | 2,228 / 2,304 | 8.07 |
| Split ordinary quadratic | 2,304 / 2,304 | 8.46 | 2,252 / 2,304 | 8.39 |
| Split half quadratic | 2,304 / 2,304 | 8.67 | 2,254 / 2,304 | 8.61 |

Each test lane uses 192 quartets per seed, with unseen pairings of magnitudes observed individually during fit. Table margins are raw gold-oriented logits. Earlier acquisition and final accuracy can give different rankings, as the ordinary and half-amplitude quadratic results show. The split key provides a factor multiplicatively, and the same increase in query curvature lowers learning-curve area there. The controlled intervention changes the even scale while keeping the odd map, 104 parameters, starting function, training tape and optimizer settings matched. It also changes the realized gradients and the feature distribution as weights learn. This establishes placement-dependent amplitude sensitivity in the generated head under this optimizer. Explanations for the original SiLU–quadratic gap and transfer to learned natural cues remain open.

A later diagnostic matches fit loss on interpolated parameter states. It retains an early colocated SiLU improvement and measures a higher held loss under stronger nuisance for both larger components. [Matched fit-loss reanalysis](MATCHED_FIT_LOSS.md)

The fitting process saved 1,344 model and optimizer checkpoints across 96 fits before sealing fitting and development metrics. The held process authenticated the lock and every checkpoint before constructing either held nuisance panel. The underlying generator and score reversal checks are shared with the first experiment. [Runner](run_gain.py)

```sh
python3.11 -B run_gain.py fit --checkpoints "$FRESH_RUN" --workers 4
python3.11 -B run_gain.py held --checkpoints "$FRESH_RUN" --lock-sha256 "$FIT_LOCK_SHA256" \
  --output "$FRESH_OUTPUT" --workers 4
```
