# Similar predictions can hide different learned dependencies

A dot head scores keys by alignment with the query. Radial attention subtracts half the squared key length before scaling. This penalizes long keys even when alignment stays fixed. Swapping this one calculation in both layers of a trained decoder tests whether the rest of the network relies on it. We freeze all parameters and restore the original rule as a sham.

![Cost and routing effects at four checkpoints](attention-swap.png)

At update 128, both models preferred their native rule on both panels for log loss and mean log rank. Top-one accuracy failed the joint gate. Positive costs mean worse predictions after switching, in millinats per target. The interaction sums the two costs.

|Panel|Dot to radial|Radial to dot|Interaction|
|---|---:|---:|---:|
|Manuals|12.20 [0.35, 24.19]|31.90 [3.89, 112.90]|44.10 [9.49, 131.66]|
|Projects|9.96 [5.82, 14.87]|16.34 [8.38, 32.90]|26.30 [17.50, 43.98]|

By contrast, native perplexity was 763.62 versus 762.78 on manuals and 251.48 versus 250.94 on projects for dot versus radial. The [direct architecture comparison](../schedule-transfer/README.md) found no clear winner. Swapping scores changed the highest effective attention weight's position in 19.8–27.3% of cases across layer, panel and model means. A second-layer change includes propagated effects from layer one. A changed attention position need not change the predicted token.

These results establish dependence on the trained scoring rule in this small setting. They cannot identify which parameters adapted, establish growth from initialization or show that radial attention gives better predictions. Intermediate checkpoints are repeated measurements. A large endpoint cost leaves open whether smaller changes would help.

Each opened panel contains 256 works with 150 targets each. Two local attention layers, three heads each, three visible positions at most. Six initializations crossed with four training orders. Approximate intervals adjust for 324 comparisons using 100,000 paired resamples of starts, orders and manual families or 133 project calls. Tail estimates are sensitive to few training runs and extreme quantiles. Both native preferences and the interaction had to pass on both panels with positive lower bounds, at least five positive start margins and all four positive order margins. The independent audit reproduced all 324 tests and 192 restoration pairs.

[Scores](scores.csv) · [Adjusted tests](tests.csv) · [Attention by head](attention.csv) · [Plot source](figure.py)
