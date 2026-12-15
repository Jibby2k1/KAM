# When the order is right and confidence is wrong

A small frozen decoder assigned higher repeat scores to the right examples. On manual pages its unadjusted scores still hurt predictions relative to counting. Fitting two numbers on 32 other files reversed the average comparison. **Keeping the score magnitude worked better than keeping only its percentile.** The registered percentile test failed to generalize across all three sources.

![Saved loss over counting on disjoint files](ranking.png)

## A worked example

Suppose the next token repeated on one example and was new on another. A model predicts repeat probabilities 0.9 and 0.8 respectively. It orders them correctly. Its mean binary loss is −log(0.9 × 0.2)/2 ≈ 0.857 nats. Guessing 0.5 twice costs 0.693. Softer predictions of 0.7 and 0.4 keep the same order and cost 0.434. A useful ranking can lose to a constant.

## What was measured?

Three frozen two-block Reuters decoders, two complementary Reuters/BillSum calibration fits per start. Each source fit uses 128 windows. One window per evaluation file, 150 next-token predictions. A piece qualifies when its decoded bytes contain at least two ASCII letters and no other characters after surrounding whitespace is stripped. A repeat is an exact eligible ID already present in the causal prefix. This measures reuse of pieces including word fragments. When no piece is available, reuse remains impossible.

Let K be the number of distinct eligible pieces in the prefix, V the eligible vocabulary size, C = logit(K/V), and L the model's log odds of repeating given eligibility. Logistic regression on the source predicts reuse from C, L, both (CL), or C plus the centered percentile of L at the same K (CR). Rank uses source-only midranks, half a pseudocount per end and nearest occupied count if needed. The sham replaces prefix IDs with fixed source-frequency neighbors before computing the percentile, preserving K. A constant is also included. For target calibration we fit an intercept and slope to each frozen score on 4, 16 or 32 nested target files. The constant only refits an intercept. Reweight each group's probabilities to match its new total while keeping within-group proportions. Noneligible probabilities stay fixed. All arms share the source-based correction for a third or later standalone space.

|Test set|Files / groups|Targets|Count PPL|Count + percentile PPL|Count + log odds PPL|
|---|---:|---:|---:|---:|---:|
|scikit-learn docs|156 / 25|23,400|1205.12|1197.70|1189.34|
|PyTorch docs|343 / 42|51,450|997.55|989.16|985.69|
|Unix manual markup|287 / 22|43,050|1705.20|1700.46|1694.93|

Perplexity is exp(mean full-token NLL) at 32 files. High absolute losses reflect a weak decoder under substantial source shift. Calibration and test groups are disjoint. Grouping uses top-level subpackages and manual name initials. Initials are an imperfect proxy for command families. Selection excludes shared runs of 32 IDs among retained windows and with specified earlier panels, not all pretraining. No KAM versus dot comparison.

## Decision

The prespecified percentile improvement over counting after 32 files was **6.18 [2.84, 10.38]**, **8.45 [4.10, 13.90]** and **2.78 [−0.41, 6.20]** millinats per total token in table order. The sham comparison also cleared only the first two panels. With zero target files neither comparison passed across projects. Retaining L alongside C beat CR at 32 files on all three by 7.00, 3.52 and 3.25 millinats. A percentile changes the score spacing and may introduce ties. This experiment cannot attribute the difference to lost information alone.

[Full scores](means.csv) · [Primary tests](decision.csv). Positive savings favor CR. Both 0 and 32 files, three comparisons and three panels form an 18-test family. Require all three seed means positive, mean ≥1 millinat and adjusted lower bound above zero on each source. Intervals use 50,000 paired bootstrap draws over test groups and starts with equal target weights, averaging source halves first. Bonferroni 95% family intervals are conditional on the chosen calibration files and limited by three starts. Four and sixteen files are descriptive.

## Why the reversal?

[Follow-up comparisons](post.csv) use a separate exploratory 12-test adjustment. After calibration CL saved 13.18, 11.96 and 6.04 millinats over count. L alone saved 12.51, 12.09 and 5.82. Adding count to L was unresolved. The CL versus CL rows compare 32 files to zero. Refitting only the intercept saved 24.66, 21.33 and 9.98 versus 26.38, 25.85 and 16.66 for both parameters. The intercept alone preserves every ordering. The fitted slopes remained positive in the 32-file CL comparison.

For two labels a and b with logits x and y, exchanging scores costs (a−b)(x−y). The normalizers cancel. Averaging over all pairs yields twice the covariance of label and logit. Under uniform permutation within an inventory size, expected damage per eligible decision is the covariance itself. [Lean algebra](Exchange.lean) · [Axiom audit](proof.log). These identities concern the loss algebra, with no generalization guarantee.

On manuals, shuffling CL scores within inventory size before target calibration would cost 21.13 millinats per total token, even though the intact CL already lost to count by 9.93. Matching within both file and inventory size left 3.87 millinats of shuffle damage. Thus correct assignment mattered even when overall confidence transferred poorly. This retrospective permutation uses eligible labels for scoring and is not an inference rule. [Aggregate diagnostics](damage.csv) · [Calibration ablations](calibration.csv) · [Rebuild the chart](draw.py).
