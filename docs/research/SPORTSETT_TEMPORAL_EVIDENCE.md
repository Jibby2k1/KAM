# Do the readers prefer the current record when both are present?

Give the reader both the player's actual current points and the same player's points from a strictly earlier game. Predict the original current total in the authentic recap. Reverse the table column order and repeat with the two numbers swapped in the target row or an unrelated matched row. Both numeric candidates and the outside-edit tokens are held fixed. The current and previous game links yield 46 connected components among 48 opened 2017 examples. Pair all three endpoints and bootstrap the components.

| Paired result, nats in log odds | Protected current first | Protected previous first | Flash current first | Flash previous first |
| --- | ---: | ---: | ---: | ---: |
| Native preference for current number | 5.495 [4.944, 6.098] | 5.590 [5.052, 6.133] | 5.642 [5.079, 6.250] | 5.727 [5.171, 6.291] |
| Target-row swap effect relative to sham | 8.470 [7.682, 9.274] | 9.049 [8.233, 9.816] | 8.672 [7.847, 9.488] | 9.410 [8.596, 10.159] |

![Mirrored column-order comparison for current preference and the genuine swap effect](../demo/sportsett-temporal-swap.png)

In both attention modes, the target-row swap reverses the native preference in 143/144 endpoint-by-game comparisons with the current column first, and 144/144 with the previous column first. The sham preserves the sign in 140/144 and 141/144 respectively. It lowers the mean current-number preference by 0.90–1.19 nats, so the paired causal contrast subtracts the effect of the matched sham. Both attention modes pass in both orders. The result isolates a temporal-label effect for the selected 2017 cases in a controlled table. The unopened 2018 season remains reserved for predictive transfer. [Admission, component sizes and per-seed effects](SPORTSETT_TEMPORAL_RESULTS.json)
