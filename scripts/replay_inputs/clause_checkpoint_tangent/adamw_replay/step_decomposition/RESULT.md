# Which parts of AdamW move the matcher toward the teacher?

From 128 to 512 labels, the trained-factor arm's realized first-order movement projects **+0.62016** onto the known teacher. Applying AdamW's observed diagonal to the current gradient accounts for **+0.50900**, about **82%** of the net projection. Replacing the current gradient with the bias-corrected first moment adds **+0.11168**. At the same scalar learning rate, the unscaled current gradient projects **+0.02749**. The accounting holds the observed denominator fixed. [Frozen protocol](PROSPECT.md) · [Verified aggregate](step-components.safe.json)

| Mean effective-matrix projection | Trained factors | Frozen factors | Direct matrix |
| --- | ---: | ---: | ---: |
| Raw gradient at the same learning rate | +0.027490 | +0.008543 | +0.009418 |
| Current gradient with observed diagonal | +0.508995 | +0.064098 | +0.067497 |
| First-moment substitution | +0.111681 | +0.031573 | +0.012367 |
| Decoupled decay | −0.000517 | −0.000050 | −0.000036 |
| Native arithmetic remainder | −1.89e−8 | +8.52e−11 | −2.01e−9 |
| Realized first-order projection | +0.620159 | +0.095622 | +0.079828 |
| Realized matrix movement | +0.655098 | +0.095622 | +0.079828 |

The learned versus frozen first-order difference is **+0.52454**. Of this, **+0.44490** is from the observed diagonal applied to the current gradient and **+0.08011** from the change to the first moment. The corresponding differences versus a direct matrix are **+0.54033**, **+0.44150** and **+0.09931**. Both diagonal comparisons favor the learned factors in all 12 pairs. The extra **+0.03494** matrix projection in the learned arm comes from finite higher-order movement, a distinct source from native optimizer arithmetic.

Under a ±25% independent stress on the current-gradient coordinate weights, the number of updates with guaranteed positive teacher work changes from **133 to 136 of 144** for trained factors, from **109 to 108** for frozen factors, and stays at **144** for the direct matrix. Eight of the trained factor model's diagonal-weighted updates still admit either sign under the stress. The exact finite-box sign test follows the Lean theorem. This analysis changes weights in the linearized accounting only, at the observed checkpoint and denominator. It makes no intervention during training and leaves the role of alternative optimizer policies to future trials. [Checked sign certificate](../formal/README.md) · [Vector figure](../../../../../docs/demo/media/clause-adamw-step-components.pdf)

Two independent replays reproduce the entire prior result byte for byte, including all **144** original checkpoint files, and separately agree on the new aggregate. Within the fixed 432-step subset, the native optimizer writes reproduce exactly for all **720** active parameter tensor updates. The first-order decomposition closes within \(2.23\times10^{-16}\) projection units. The safe result digest is **e08746f31f662741bfd654fecf8390780bfc2425c437ac18850fd9b265ab2195**. This replay uses the original generated training panels and the same original native optimizer. [Prior replay](../RESULT.md) · [Renderer](plot_step_components.py)
