# Which probability changes accompany a better rank?

Analyze the frozen ordinary-training prefix gate on the opened RFC and CORDIS panels. Use starts 50411–50416 and four orders for each scorer. Each work contributes 150 targets, with equal weight for all 1,024 works per panel. The scalar is the development-selected constant mixture weight. The sham gate is trained on displaced development features. Both gates receive aligned features at evaluation.

**Positive means added cost or an event frequency.** The labels scalar and sham denote real gate minus that reference. These signs reverse the corresponding gain convention in the earlier gate analysis. Costs use natural logarithms.

## Two exact decompositions

For the observed token with probability p, rank k and cumulative probability M through rank k, break probability ties by ascending token ID. Compute the following terms before subtracting the reference.

    NLL = −log p = log k + log(M / (k p)) − log M.

The concentration cost log(M / (k p)) measures how much the average probability through rank k exceeds the observed token probability on a log scale. Tail cost −log M increases with the probability left outside this set. The leading set can change between predictions. Either cost can rise when rank improves.

Report nine quantities per comparison.

| Metric | Per-target meaning |
|---|---|
| nll | Change in negative log likelihood |
| logrank | Change in log rank, negative for a better rank |
| concentration | Change in concentration cost |
| tail | Change in tail cost |
| flip_rate | Fraction with strictly better rank and strictly larger loss |
| flip_nll | Loss change times the indicator of this event |
| worse_nll | Loss change times the indicator of strictly worse rank |
| tie_nll | Loss change times the indicator of unchanged rank |
| improved_nll | Loss change times the indicator of strictly better rank with unchanged or lower loss |

The four loss contributions partition the targets. Average each over **all targets**, counting zero outside the event. Check that the last four sum to the NLL change and that the three rank and probability terms also sum to that change, separately per fitted model and document. In events.csv report the ratio of pooled flip_nll to pooled flip_rate as a descriptive conditional mean, blank when no flip occurs. This ratio receives no interval or decision. The other three event frequencies are unavailable from these summaries.

## Uncertainty and decisions

Reproduce the paired Cartesian bootstrap of xpieceprefixgate-v1. Restart PCG64(52177) for each panel. Draw 50,000 rows of six starts followed by 50,000 rows of four orders and then 50,000 rows of 1,024 RFC document indices or 166 CORDIS master-call indices, row-major int64 with replacement. Keep every project of a sampled call with its multiplicity. Divide by 24 times the sampled work count. Pair all metrics, contrasts and scorers on the same draws within each panel. Use linear percentile endpoints at 0.025/72 and 1−0.025/72 for one Bonferroni family of nine metrics × two references × two scorers × two panels.

For each reference independently, call concentration a positive contributor only if its adjusted lower bound is strictly positive in both scorers on both panels. Apply the same rule separately to tail cost. Both, one or neither can pass. A failed rule leaves that shared claim unresolved. Separately flag a shared loss increase with improved rank only when all four NLL lower endpoints are positive and all four log-rank upper endpoints are negative. Sign counts by start and order and the event partition are descriptive. No minimum effect size, architecture comparison or promotion rule applies.

These identities account for observed changes without isolating causes. Positive flip costs are partly definitional. A better mean rank with worse mean loss can also occur across different targets. These are exploratory intervals on previously opened sources conditional on the fits, corpus and calibration choices. Organizations recur across CORDIS funding calls.

## Reproduction scope

Run `python events.py` for token-level checks, `python infer.py --self-test` for synthetic paired draws and `python decision.py` to reproduce decisions from the published tests. Run `python plot.py` to draw the chart from the aggregate event contributions. The group vector contains integer cluster labels only. The full interval calculation via `tables(data)` requires per-document outputs kept outside this aggregate release. The Lean example can be checked independently with the two sibling proof folders.
