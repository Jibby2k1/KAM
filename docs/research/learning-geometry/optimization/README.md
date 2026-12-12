# Does Fisher weighting add information after calibration?

The residual adds predictive value after a centered slope on three previously opened panels. Only APNIC separates it from all the tested two-coefficient controls. Web was primary. No panel supports a sign reversal.

![Paired incremental loss savings](slope.png)

The ordinary and Fisher-weighted regressions tried to reproduce an earlier memory gate. Improved agreement with that gate had coincided with worse Web word prediction. Even matching average copy rates left a deficit. In the earlier decomposition, following the part of Fisher minus ordinary orthogonal to an intercept and slope helped, yet sharpening the ordinary gate alone helped more. This comparison asks whether the two gains coexist.

For seeds 1101–1103 we reconstructed the original centered slope and held its fitted, calibrated step fixed. Starting at that gate h, each arm adds b h(1−h) r. The original normalized residual r is bounded by one in magnitude. The alternative second directions are an intercept, squared normalized slope, residual from shuffled regression weights, and permuted residual values (fresh draws from fit on later panels). Using 109,449 positions from 128 fit hosts we optimized b in [−1,1]. Another 57,173 positions from 64 disjoint hosts chose the multiplier among 0, ¼, ½, ¾ and 1. The three residual steps were +0.584, +0.577 and +0.700, all retained in full. The slope stayed frozen throughout, so this does not compare joint optima.

| Open panel | Saved vs slope | vs slope + squared slope | vs slope + shuffled weights |
|---|---:|---:|---:|
| Web · 64 hosts | 0.323 [0.085, 0.563] | 0.204 [−0.057, 0.458] | 0.186 [−0.019, 0.400] |
| APNIC · 44 dates | 0.830 [0.538, 1.104] | 0.553 [0.260, 0.824] | 0.794 [0.542, 1.034] |
| DataCite · 31 dates | 0.822 [0.144, 1.781] | 0.294 [−0.273, 0.980] | 0.869 [0.205, 1.858] |

All 45 seed-by-panel-by-comparator gains were positive. Both the intercept addition and literal shuffle lost on every panel with positive lower endpoints for the residual advantage. These are exploratory pointwise paired 95% percentile intervals in millinats per target, from 24,000 host or date resamples carrying three fixed seeds and recomputed token counts. The specified reversal rule also required negative coefficients. The positive result is descriptive. Testing many arms on opened data limits generalization.

[All comparisons](slope.json) give the mean and lower and upper limits in that order. [Additional comparisons](posthoc.json) reconstruct gains over earlier single policies. Against ordinary, combining both steps saved 1.604, 1.885 and 2.383 millinats respectively. Against the earlier intercept alone on DataCite it saved 0.277 [−0.220, 0.790]. [Finite-step proof](BOUND.md).

## Does a Fisher step help learn a query?

Yes on the poorly conditioned synthetic task. With equally scaled features the simple gradient finished slightly ahead of Fisher. This is an independent test of how to move parameters. It cannot establish why the earlier fixed gate residual worked.

![Learning curves with pointwise 95% seed intervals](query.png)

An 8 × 8 linear query scores 12 keys. The teacher generates probabilities from standard Gaussian inputs and a unit-norm matrix. The learner sees a rotated context, with coordinates first scaled geometrically from 1 to 1/16 or all left at unit scale. Both versions have the same teacher law and attainable predictions. Each of 16 paired seeds starts at zero and uses 64 fresh batches of 1,024 sampled labels. Held loss averages over the full teacher law on 4,096 separate contexts per seed. Starting excess loss was 369.600 millinats.

Adam uses learning rate 0.015 and standard moments. For each step the ordinary negative gradient and the negative gradient preconditioned by the inverse model Fisher (ridge 0.001 times mean diagonal) both take the scalar length matching Adam's actual mean forward predictive KL on that training batch. Each method moves from its own current parameters. Maximum absolute mismatch across conditions was below 1.2 × 10⁻¹¹ nats. The budget changes across conditions. Held movement is measured separately.

| Input scales | Method | Final excess loss | Saved per update | Train KL per step | Held KL per step |
|---|---|---:|---:|---:|---:|
| 16 to 1 | Fisher | 1.241 | 5.756 | 0.344 | 0.347 |
| | Adam | 86.568 | 4.422 | 0.344 | 0.344 |
| | Gradient | 146.738 | 3.482 | 0.344 | 0.341 |
| Equal | Fisher | 1.360 | 5.754 | 0.789 | 0.798 |
| | Adam | 5.083 | 5.696 | 0.789 | 0.783 |
| | Gradient | 1.331 | 5.754 | 0.789 | 0.768 |

All values are millinats per prediction. Saved per update is the drop in held excess loss divided by 64. For unequal scales the final savings over Adam were 85.327 [76.623, 93.441] and over gradient 145.497 [135.897, 154.979]. Averaging across post-update checkpoints gave 113.038 [105.608, 120.373] and 150.098 [142.081, 158.202]. All four required lower limits cleared zero. With equal scales Fisher led gradient on average by 1.164 [1.106, 1.222] but trailed at the endpoint by 0.028 [0.005, 0.051]. The bands and intervals use 24,000 paired seed bootstrap draws. Neither a tuned optimizer comparison nor a time advantage was tested. The dense solve costs extra, and the synthetic result gives no guarantee for a decoder trained on natural text.

[Query aggregates](query.json) use 1 for unequal and 0 for equal scales. Triples give mean and 95% limits in millinats. Gaps are baseline loss minus Fisher loss. The trajectory array holds step means in Adam, Fisher, gradient order. Columns are excess loss, held saving, train KL, held KL, parameter step norm, first variation, second variation and cubic bound, in nats except for the norm. Both finite-step formulas passed for all 6,144 arm updates within 10⁻¹⁰ nats.
