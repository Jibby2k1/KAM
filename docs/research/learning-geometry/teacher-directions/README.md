# Is imitation a smaller version of the direct update?

![Comparison of coefficient steps](steps.png)

For tokens already present in a prefix, the two fitted updates point in similar directions. For candidates absent from that prefix, they disagree much more. Both teacher updates are small. The distinction persists if we leave out the intercept.

| Group | Coordinates | Mean cosine | Relative length | Fraction recovered by rescaling |
|---|---|---:|---:|---:|
| Seen | 14 slopes and intercept | 0.904 | 3.84% | 81.94% |
| New | 14 slopes and intercept | 0.309 | 7.91% | 11.44% |
| Seen | Slopes only | 0.858 | 4.05% | 74.33% |
| New | Slopes only | 0.351 | 7.73% | 14.33% |

Each point compares two auxiliary confidence readers fitted to the same decoder. The horizontal axis measures direction. A cosine of one means that stretching the shorter vector can match the longer one exactly. The vertical axis measures the size of the teacher step divided by the size of the direct step. The steps start at the unchanged multiplier of one. Results average 64 paired fits, with four related settings in each of 16 starts.

## Derivation

Let d be the directly supervised update and q the teacher update. We choose a nonnegative number a to minimize ‖d − aq‖². Expanding gives ‖d‖² − 2a⟨d,q⟩ + a²‖q‖². The minimizer is max(0, ⟨d,q⟩/‖q‖²). The resulting fraction of squared error removed, compared with predicting zero, is max(0, cos θ)². We average these individual fractions. This differs from squaring the average cosine.

We allowed a different best multiplier for each pair, using the direct weights as a reference. This measures a geometric limit in the chosen standardized coordinates. It does not measure prediction quality or establish that the teacher would improve if scaled. Correlated features can make very different weights produce similar outputs.

## Partial check on real inputs

We evaluated just the first ten feature contributions, leaving out the four decoder summaries and the intercept. On 15,000 previously examined Kubernetes positions, the corresponding recoverable fractions were 86.9% for seen tokens and 6.6% for new ones. With the intercept included these changed to 93.1% and less than 0.1%. This is a partial linear calculation before clipping. Its sensitivity to the intercept is one reason to measure the complete function.

[Diagnostic values](angles.csv) · [Controlled target comparison](../teacher-targets/) · [What correlation does to parameter interpretations](../cancellation/)
