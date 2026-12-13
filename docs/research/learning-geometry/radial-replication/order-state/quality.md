# How much did accuracy of the probability forecasts change?

![Average forecast loss and sensitivity to order](history.png)

This separate exploratory analysis averages each model’s clean negative log likelihood across both training orders. For each report the variance across the two orders is one quarter of the squared loss difference. It can fall even if the average prediction gets worse.

With initial weights, giving Adam the history of a trained model reduced this variance by 66.8% for dot and 66.7% for radial. Average loss savings were 8.42 [−1.93, 21.42] and 8.73 [−1.61, 18.90] millinats per target. Both intervals allow harm.

With trained weights, keeping Adam history saved 1.08 [0.64, 1.50] and 1.24 [0.80, 1.81] millinats per target. Whether the benefit differed between initial and trained weights remained uncertain. The weights themselves carry 512 extra training batches. Their advantage cannot establish an equal-compute gain.

We used 12 starts and 1,024 previously studied PNNL reports. Paired resampling across starts and reports adjusts for 126 comparisons. These intervals are conditional on this panel and the chosen questions. In the tables, C denotes fresh, W denotes trained, weights come first, and H denotes Adam history.

[Cell means and perplexities](cells.csv) · [Paired contrasts](contrasts.csv) · [Head contributions](RESULTS.md)
