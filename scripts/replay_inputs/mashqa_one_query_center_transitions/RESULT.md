# What the one-query center repairs

All estimates preserve the exact serialized score difference across the questions on every paired trial on the 772-component MASH-QA assessment. The paired midpoint can in principle balance any original trial whose directional gap is positive. This is an evaluation-only upper bound.

| Count over 3,860 component-by-fit trials | Conditional | Global | Donor |
| --- | ---: | ---: | ---: |
| Strict successes before correction | 364 | 364 | 364 |
| Original failures repairable by a perfect shared center | 1,645 | 1,645 | 1,645 |
| Original failures with a wrong directional gap | 1,851 | 1,851 | 1,851 |
| Repairable failures restored by this estimate | **266** | 130 | 107 |
| Previously strict successes lost | **74** | 134 | 92 |
| Strict successes after correction | **556** | 360 | 379 |

The conditional estimate repairs **16.17%** of the theoretically repairable failures. Its median maximum residual midpoint contrast over exclusive pairs falls from **1.785 to 1.331** on the original score scale. Global and donor reach 1.803 and 1.740. Of the 69 trials with every shared support present in both original top-five lists, 32 lose that property under conditional centering. The cohort-wide average shared-support recall nevertheless rises. This distinguishes improvements in the average from losses among originally complete cases.

The left and right endpoints align only during owner grading, after both complete blind ranking releases authenticate. The analysis exactly checks the smaller margin as half the directional gap minus the absolute residual midpoint contrast. [Validated aggregate](owner-transitions-v1.safe.json) · [Preregistered scope](PROSPECTIVE_E484.md) · [One-query baseline and treatment outcomes](../mashqa_one_query_center/README.md)
