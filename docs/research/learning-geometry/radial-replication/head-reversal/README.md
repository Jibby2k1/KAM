# What changes when the displacement reverses?

On 1,024 previously studied PNNL reports, reversing an equal-length edit exposed two effects in the second-layer head that looked back most. Moving either way had a positive average cost, but moving toward the donor cost less than moving away. Only dot showed a clear difference in that asymmetry between heads. Neither scorer showed a clear difference between heads in the average cost.

## Read one row

We exchanged older values across two reports while keeping the attention weights fixed. After projecting back into the 192-dimensional residual stream, we shortened the larger of the two heads’ edits to match the smaller one at every query. We then tested both adding and subtracting the same vector. This compares two directions on the same line. Reversing a displacement need not produce a natural model state.

For the second-layer dot head that looked back most, moving toward the donor changed loss by −3.55 millinats per target. Moving the same distance away changed it by +18.47. The average is +7.46 and half their difference is −11.01. These partly cancel in the forward edit. The forward effect alone remained unresolved.

| Layer-two cost in millinats per target | Dot | Radial |
|---|---:|---:|
| Average cost in the least-local head | 7.46 [4.27, 12.83] | 8.37 [5.40, 12.42] |
| Half difference in the least-local head | −11.01 [−17.09, −4.24] | −6.72 [−12.20, −1.33] |
| Average cost gap between heads | 1.52 [−0.41, 5.58] | 1.86 [−0.43, 4.74] |
| Half difference gap between heads | −8.22 [−15.08, −0.78] | −3.65 [−9.54, 2.67] |

![How the gap changes with direction](reverse.png)

## Interpretation

The gaps subtract the most-local head from the least-local head. The two primary comparisons required support under both scorers. Neither passed. The difference between the dot and radial decisions cannot establish a difference between architectures. The secondary result within the least-local head held for both. These finite edits do not uniquely determine a gradient or curvature, as the [Lean counterexample](proof/README.md) shows.

Each fit used 512 fixed report pairs and 150 targets per report. The 50,000 paired bootstrap draws resampled starts, orders and pairs. Intervals adjust across 136 comparisons. Decisions also require consistent signs across orders and at least five of six starts, agreement between NLL and log rank and a minimum absolute loss change of one millinat per target. The panel was already open. This is a mechanism diagnostic.

[Protocol](PLAN.md) · [Scores](scores.csv) · [Tests](tests.csv) · [Decisions](decision.log) · [Independent verification](audit_reverse.log)

The [separate exploratory midpoint analysis](shape/README.md) can be rerun from the published coordinate tables. The head experiment’s raw replay scripts require private training inputs and per-report receipts. This release includes aggregate scores, code and the completed audit.
