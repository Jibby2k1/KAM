# Longer-range heads on European research summaries

Disabling older keys in the second-layer head that used them most hurt predictions more than disabling them in the head that used them least. This held in all 24 fits per scorer. We selected heads on development windows and froze the trained models. We changed the documents from PNNL reports to 1,024 CORDIS project objectives.

## Which intervention mattered?

| Layer two, millinats per target | Dot | Radial |
|---|---:|---:|
| Suppression cost, least local | 85.39 [61.93, 107.82] | 98.01 [74.13, 129.74] |
| Suppression gap, least minus most local | 75.91 [52.26, 96.73] | 86.50 [61.63, 118.39] |
| Exchange gap | 75.68 [48.78, 100.75] | 82.12 [52.74, 117.96] |
| Exchange gap at equal displacement | −3.20 [−7.85, 2.91] | 1.54 [−2.71, 6.82] |
| Reduction in gap | 78.88 [54.05, 103.63] | 80.58 [48.92, 117.55] |

Suppression redistributes attention to the last three positions. Exchange keeps attention weights fixed and substitutes the partner's older values. Matching scales both projected edits to the smaller length at each query. The reduction passed for both scorers. A remaining difference or specificity against the fixed direction scramble was unresolved. This limits what a large exchange effect can tell us about specialized content.

Removing 50 pairs with shared organizations left suppression gaps of 73.92 and 84.61 millinats. Dropping one funding call at a time gave 74.91–76.94 and 85.51–87.31. Calls can still share organizations. [Source and exclusions](intake/SOURCE.md)

## Early selection

The update-32 rule failed its joint test. Compared with the other two heads, the selected head's final cost gap was 65.77 [16.15, 91.64] for dot and 44.22 [−38.91, 113.29] for radial. The improvement over initialization was 72.12 [−27.52, 131.40] and 21.99 [−102.45, 138.47]. At update 128, a secondary comparison gave gaps of 70.42 [41.93, 92.78] and 78.63 [20.28, 116.39]. The timing tests reuse identical training trajectories across documents.

The panel contains 153,600 targets in 166 calls. The 50,000 paired bootstrap draws resample starts, training orders and whole calls. Intervals account for 248 tests. [Transfer protocol](PLAN.md) supersedes source-specific details of the original analyses. [Resampling](CLUSTER.md) · [Intervention tests](matching_tests.csv) · [Timing tests](timing_tests.csv) · [Independent checks](audit.log)
