# A true timing bit beats noise and loses to omission

The timing indicator is determined by the ordered token pair at all 5,234,688 tested positions. We checked the rule against archived masks, dropping the first eight positions of each window so that the boundary restriction is inactive. Thus I(next token, bit | pair) = 0 for every distribution satisfying the rule. Permitting a model to use this deterministic feature still changes its finite-data predictions.

Over 290,816 targets per opened panel the pair estimator backed off directly to the current-token model achieved 4.804 nats on XSum and 4.998 on arXiv. Adding the bit as an intermediate backoff context cost 0.133 [0.128, 0.137] and 0.238 [0.229, 0.247] nats per target. The real bit saved 0.061 [0.059, 0.063] and 0.016 [0.013, 0.019] versus randomized vocabulary partitions. These intervals condition on the trained tables and 16 fixed random draws. The two-sided family adjustment covers four comparisons across paired evaluation blocks. The registered improvement criterion fails.

For the observed target let r be its count following this pair, N the number of training occurrences and T the number of distinct observed continuations. Interpolated Witten–Bell predicts (r + Tq)/(N + T) for a lower-order probability q and backs off completely if unseen. Replacing q with the bit estimate changes the prediction by exactly T/(N+T) times the lower-order change. Seen pairs contributed 0.121 of the XSum cost and 0.177 on arXiv. The calculation gives a prediction identity, not a linear decomposition of log loss.

[Plan](PLAN.md) · [Scores](results.csv) · [Code](bit.py). Next isolate duplicated observations from the effect of selecting a meaningful partition. The random mask preserves vocabulary count, not event frequency.
