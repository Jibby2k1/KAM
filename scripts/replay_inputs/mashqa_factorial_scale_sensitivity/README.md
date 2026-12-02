# How common score scale affects the MASH-QA diagnosis

Multiplying the new checkpoint by any positive constant leaves every original rank and tie unchanged. Its center or direction can still cross a margin threshold when combined with the corresponding field from the original checkpoint. This exact replay ranges over fixed relative scales on all 772 paired inventories and five fitted seeds. At scale 1 it reproduces every original strict pattern and all four metric points, including per-seed results. [Sharp scale theorem](../retrieval_factorial_scale_lean/README.md) · [Original score intervention](../mashqa_center_direction_factorial/README.md)

| Training comparison | Relative score scale | Center effect range | Direction effect range | Interaction range |
| --- | --- | ---: | ---: | ---: |
| Equal shared mass | 0.9 to 1.1 | [−1.81, +1.67] | [−1.88, +1.61] | [−0.31, +0.23] |
| Equal shared mass | 0.5 to 2.0 | [−10.56, +10.32] | [−10.53, +10.35] | [−6.19, +0.23] |
| Swapped shared mass | 0.9 to 1.1 | [−1.58, +1.99] | [−1.94, +1.63] | [−0.08, +0.36] |
| Swapped shared mass | 0.5 to 2.0 | [−10.47, +10.41] | [−10.36, +10.52] | [−6.11, +0.39] |

All effect units are strict ranking percentage points. Endpoints give the exact center and direction extrema. The interaction also considers every distinct interior cutoff and open segment, including exact ties. Four original components contain just one exclusive comparison and obey the sharper interaction bound at every analyzed scale. These deterministic ranges hold the source cohort fixed. The signed original training comparison is independent of which point in the range is used.

![Exact ranges for score-field attribution. All four near-scale ranges cross zero, and the wider ranges extend past ten points.](../../../docs/demo/media/mashqa-factorial-scale-sensitivity.png)

[Exact safe aggregate and subgroup results](receipts/scale.safe.json) · [Owner replay](source/README.md) · [Figure source](plot_scale.py)
