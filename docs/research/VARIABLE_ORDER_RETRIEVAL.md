# Does the learned receiver beat a variable-order count cache?

A variable-order count cache predicts the next token from exact matches between the current suffix and older prefixes. On three frozen KAM checkpoints it beats the sharpened learned receiver on development, federal prose, and NASA prose. It still wins when restricted to the exact older positions returned by the learned receiver. Giving it the remaining older positions produces a further gain by recovering some tokens that the shortlist omitted.

![Counting improves log loss even on the same shortlist. Broader access gains mainly where older history contains a continuation missing from the shortlist, and costs likelihood where no old occurrence can emit the answer.](../demo/variable-order-retrieval.png)

## What the cache estimates

Suppose a shorter suffix puts probability 0.20 on a token. A longer suffix has three old matches, two yielding that token and one yielding something else. The cache combines the two observed target counts and two pseudo-observations from the shorter model. The longer-order probability is (2 + 2 × 0.20) / (3 + 2) = 0.48. If there are zero matches, the distribution falls back to the shorter order. At order zero, it combines the older token histogram with the frozen local model.

The tested family searches maximum orders 4, 8, and 16, plus smoothing strengths 0.25, 1, and 4 per distinct continuation. It also tests longest-suffix histograms. A six-coefficient gate mixes the cache with the frozen local prediction. It receives local entropy, the cache's largest probability, its overlap with local probabilities, exact match length, and cache entropy. Endpoint choice uses 32 fit-side validation hosts and the other 96 fit hosts for fitting. The selected variant is refit on all 128 before replay. All three seeds select order-four backoff with smoothing strength one. All constant-mixture selections choose the longest-suffix order-four histogram. The count family follows a long history of prediction by partial matching. [Cleary and Witten](https://doi.org/10.1109/TCOM.1984.1096090)

## What the matched comparison identifies

| Archived role | Groups | Count on the same shortlist vs. sharpened receiver | All-position count vs. same-shortlist count | All-position count vs. sharpened receiver |
| --- | ---: | ---: | ---: | ---: |
| Development | 128 | +9.43 [7.43, 11.58] | +11.06 [7.58, 15.29] | +20.49 [15.48, 26.48] |
| Federal | 18 | +14.42 [4.83, 28.95] | +16.17 [11.63, 21.26] | +30.59 [19.65, 45.84] |
| NASA | 20 | +10.72 [7.05, 14.51] | +5.80 [2.31, 9.41] | +16.51 [10.38, 23.19] |

Scores are gains in millibits per byte, with paired 95% host or document bootstrap intervals and the effect averaged over three paired seeds. All-position counts also beat the fit-selected constant cache mixture and the foreign-history sham on all roles.

Holding the older positions fixed preserves the count advantage, so extra access cannot account for the whole gap. The same-shortlist test changes the value estimator and its gate features. It identifies the advantage of that receiver combination under equal access. It leaves the effect of smoothing alone unresolved.

The broader pool contains the observed token when the shortlist misses it on 19–23% of scored token positions. These positions account for the positive bulk of the all-access gain. When the target is absent from the entire older pool, added access lowers likelihood and offsets 9.4–10.7 millibits per total byte. Adding extra old positions can introduce distractors and still requires calibration. Three Lean identities verify exact zero-count backoff, the direction of the posterior update, and the dilution caused by adding distractor observations at fixed smoothing mass. [Lean proof](CountBackoff.lean)

The chronological documents in this comparison were previously scored by the archived receiver. The replay supports a strong baseline and two mechanisms at a frozen backbone. It leaves learned contextual gains beyond exact counts and end-to-end pretraining effects unestablished.

Both HPG arrays (55212153 and 55212488) completed all six RTX 6000 tasks with zero Bala reservations. All-position document scores replay within 1.2e−13 nats in the shortlist experiment. [Endpoint selection and paired results](VARIABLE_ORDER_RETRIEVAL_RESULTS.json) · [Matched access and recall strata](VARIABLE_ORDER_SHORTLIST_RESULTS.json)
