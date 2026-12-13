# Do longer-range heads use a special direction?

On 1,024 previously studied PNNL reports, swapping older values in the less local second-layer head cost 63.92 more millinats per target for dot and 72.02 more for radial than in the most local head. Equalizing the sizes of the changes reversed the dot gap to −6.70 and left radial unresolved at −1.78. Blocking older text still hurt the less local head more in both models.

## How the test works

For each fit we ranked three heads by how much attention they gave the current and two previous positions on eight development windows. We kept those choices fixed. At each query we exchanged older value vectors with a paired report while keeping the original attention weights. We measured the resulting displacement after the attention output projection, before adding the residual connection.

![Geometry and measured lengths](geometry.png)

In layer two the average dot displacements were 3.149 and 0.831. The size difference alone makes the raw exchange hard to interpret. At each query we shortened the larger displacement to match the smaller one. This retained 21.9% of total length in the least-local dot head and 82.9% in the most-local head. The radial figures were 26.2% and 82.6%.

For a control, we scrambled the same 192 coordinates and signs in both matched displacements. That preserves lengths and their angle in exact arithmetic, as [verified in Lean](proof/README.md). A single transformation may leave the head’s usual output space. The largest measured length error after rounding was 1.34 × 10⁻⁷ or less.

## What changes the predictions?

![Paired loss gaps](heads.png)

Each number is a difference in loss costs between the least-local and most-local second-layer heads, in millinats per target. Positive means the intervention hurt the least-local head more.

| Contrast | Dot | Radial |
|---|---:|---:|
| Raw exchange | 63.92 [39.82, 86.25] | 72.02 [46.09, 104.10] |
| Equal lengths | −6.70 [−13.51, −0.14] | −1.78 [−6.97, 5.06] |
| Raw minus equal lengths | 70.62 [48.93, 92.68] | 73.80 [46.74, 107.45] |
| Equal lengths minus scrambled | −7.79 [−17.92, 1.34] | −2.80 [−10.70, 5.30] |
| Remove older keys | 63.76 [40.05, 81.62] | 77.24 [54.73, 103.56] |

The raw gap shrank reliably. Neither model passed the test for a difference from scrambled directions. Both models benefited from retaining older keys in each selected head, relative to redistributing attention across the latest three positions. Removing older keys in the least-local head cost 74.56 versus 10.80 for dot and 90.09 versus 12.86 for radial. The suppression gap was larger in layer two than in layer one for both.

This supports different uses of older information in these fits. It leaves open the contributions of direction and downstream sensitivity. It establishes neither a distinct semantic circuit nor superiority of radial scoring.

## Evidence and scope

Each report contributes 150 targets. We paired 512 report pairs with six starts and four orders per scorer, using width 192 at update 2,048. The 50,000 paired bootstrap draws resampled starts, orders and report pairs with Bonferroni adjustment over 136 comparisons. Decisions also require agreement in log rank, effect size and consistency across starts and orders. These are exploratory results on a previously opened panel.

[Protocol](PLAN.md) · [Tests](tests.csv) · [Scores](scores.csv) · [Geometry](geometry.csv) · [Decisions](decision.log) · [Audit](audit.log)
