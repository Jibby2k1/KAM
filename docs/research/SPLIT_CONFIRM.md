# Can a memory reader improve by separating two decisions?

[Study protocol](SPLIT_CONFIRM_PROTOCOL.md) · [Full results](SPLIT_CONFIRM_RESULTS.json) · [Mathematical conditions for transfer](HYBRID_SHIFT.md) · [Forecast code](receiver_checks/split_forecast.py)

**The combined reader passed its independent test.** On 23 SRON space research articles, it reduced perplexity to **26.603** from **28.174** with stock copying and **27.509** with the original learned reader. This is a 5.58% reduction relative to stock. All three seeds passed both margins. The simpler diagonal optimizer produced an almost identical combined reader.

![Gain over each parent on two development sources and the independent SRON source, beside all nine perplexities](../demo/transfer-plane.png)

The horizontal coordinate shows the contribution of a better distribution among remembered tokens. The vertical coordinate shows the gain from restoring the original copier’s event and outside probabilities. Both coordinates must be positive to beat both parents. The dotted diagonal marks equal gains. [Exact transfer conditions and sharp shift bound](HYBRID_SHIFT.md)

## What changed?

At each step the reader needs to answer two questions. **Is the next token in memory?** And **if so, which token?** On [two previously studied publishers](SUPPORT_SPLIT.md), stock copying made the better first prediction. The six-weight model made the better second one.

We fixed a reader that combines them before evaluating another publisher. Let $S$ be the candidates visible in earlier context, $p$ the normalized stock copier, and $q$ the learned distribution restricted to $S$ and normalized there.

$$
h(y)=
\begin{cases}
p(S) q(y) & y\in S,\\
p(y) & y\notin S.
\end{cases}
$$

Take a stock prediction giving two remembered words probabilities 0.12 and 0.48. It reserves 0.40 for everything else. Suppose the conditional reader prefers the first word three to one. The combined prediction gives those words 0.45 and 0.15. Every other probability stays put. This simple substitution needs no knowledge of the next word and no further training. It also gives up the earlier reader’s guarantee to preserve the native decoder on misses. Here we preserve the stock copier on misses.

## How the test was separated from discovery

We froze the choice on APNIC and DataCite and tested one distinct publisher, the [SRON English news archive](https://www.sron.nl/en/news/). The initial 2026 source check left just seven articles and 6,696 targets. Before any model scoring, we extended the period to January 2025 through December 10, 2026, strengthened citation and language cleanup and retained the minimum of 20 articles, 12 dates and 20,000 targets. Of 63 dated entries, 38 were short, one had conflicting dates and one contained Dutch prose. The final 23 articles on 22 dates supplied 197 windows and 23,772 target tokens per seed. The first eligibility check contributes no separate evaluation.

The audit covered 177,618 rows in 38 historical roles, including update data and both discovery publishers. We screened source identifiers, normalized 64-byte spans and 13-word sequences across each full context and target. No recorded domain or window exclusions were triggered on the admitted set. The checks cover the available archive. One target includes 92 bytes of a cited paper title within 50,432 target bytes. Dates were checked against publisher metadata. Consecutive windows can share context.

Three paired seed replays verified decoder and Adam state hashes at steps 0, 8, 32 and 128. We reused the frozen full Fisher coefficients at step 128. No evaluation article contributed to updates or selection. All arms formed whole probability distributions before gathering target probabilities. Replacing the scoring labels with two different placeholders on the first batch gave identical predictions. The [exhaustive local fixture](receiver_checks/test_split_forecast.py) separately covers 799 row and outcome combinations.

The primary rule required at least 0.005 nats per target over **each** parent in **each** seed, plus a positive lower endpoint on both paired 95% intervals. The intervals resample 22 publication dates with replacement 4,000 times, keeping three seeds together and weighting by token count. They do not estimate uncertainty over new publishers or new training seeds.

## What transferred?

| Predictor | All 23,772 targets | 16,982 hits | 6,790 misses | Combined reader gain, millinats per total token |
| --- | ---: | ---: | ---: | ---: |
| Native decoder | 39.222 | 14.738 | 453.611 | +388.223 [338.602, 438.705] |
| Stock copier | 28.174 | 8.597 | 548.534 | **+57.389 [51.672, 63.244]** |
| Original constrained reader | 27.509 | 8.970 | 453.611 | **+33.499 [29.727, 37.153]** |
| **Combined reader** | **26.603** | **7.933** | 548.534 | Reference |

The smallest seed gains were 57.117 millinats against stock and 32.361 against the constrained reader. Both exceed the required 5. Every stock miss probability was exactly preserved. Relative to the constrained reader, hits contributed +87.771 millinats and misses contributed −54.272 per total target. That is the cost of keeping the copier's estimate of the probability of a hit. The benefit depends on the mix of contexts. Maximum probability normalization error was below 1.5 × 10⁻¹⁵ and the largest per-target decomposition discrepancy was below 2.7 × 10⁻¹⁵ nats.

## Which learning method deserves credit?

Keep the stock event mass and outside probabilities in **every** row. Only the conditional distribution on remembered words changes. These comparisons were secondary.

| Conditional distribution | Perplexity | Combined reader gain, millinats per target |
| --- | ---: | ---: |
| Native conditional | 37.930 | +354.724 [307.320, 403.098] |
| Frozen scalar | 27.622 | +37.607 [30.914, 44.736] |
| Static affine | 26.639 | +1.374 [0.572, 2.211] |
| Adam 0.03 | 26.662 | +2.206 [1.222, 3.203] |
| Adam 0.10 | 26.619 | +0.599 [−0.077, 1.217] |
| Diagonal Fisher | 26.606 | +0.137 [−0.082, 0.357] |
| Full Fisher | 26.603 | Reference |

The large effect comes from **which probabilities the reader replaces**. The smaller gap between full and diagonal Fisher remains unresolved. Two of three seeds favor diagonal. This experiment establishes a useful frozen readout change on one new publisher. It leaves end-to-end pretraining and a matched KAM versus dot-attention architecture comparison open. The development pair motivated the rule, so the three publishers cannot be counted as three independent confirmations.

## Could a single date explain the result?

This check was added **after** seeing the result. With each publication month removed in turn, the gain ranged from 56.429 to 59.649 millinats over stock and 32.380 to 35.056 over the constrained reader. Every individual seed stayed above the original 5-millinat threshold under each of the 11 month omissions and each of the 22 date omissions. Omitting all 1,102 tokens from the date containing the cited title left gains of 56.846 and 33.458.

Resampling the 11 months instead of the 22 dates gave intervals of [51.177, 63.446] and [29.161, 37.359]. The full versus diagonal interval still includes zero. These checks reuse the same evaluation. [All sensitivity estimates](SRON_SENSITIVITY_RESULTS.json)
