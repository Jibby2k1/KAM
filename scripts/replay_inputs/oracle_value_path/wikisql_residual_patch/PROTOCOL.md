# Where does the Flash residual help the WikiSQL reader?

Use the **same 48 WikiSQL source components**, the strict compact input with six reserve foils (`61faa7d69092addeb73481746c4b0d3ff269a6eeeb1861a1b6f05d3c682d686b`), the factual, changed and source-sham worlds, and both option orders. Reuse the frozen endpoint fits at seeds 731201, 731211 and 731221. Full Flash and protected backbone scores must reproduce their previous per-presentation margins. The frozen residual adapters run in both policies. [Locked source and previous native read](../../../../docs/research/WIKISQL_GOLD_FLASH.md#matched-oracle-results-on-all-48-pairs)

## Residual intervention

Replace protected hidden states just after decoder blocks 9, 17 and 25, indexed 8, 16 and 24 in the implementation. These are early, middle and late sites in the same 32-block network. The donor is always the identical prompt, world and option order under full Flash. Compare two causal locations independently at each depth.

| Position | Intervention | Matched sham |
| --- | --- | --- |
| Evidence | Replace the exact answer-cell edit span with the Flash residual | At those same rows add an orthogonal perturbation of the same displacement norm |
| Answer | Replace the final query row with the Flash residual | At the same row add an orthogonal perturbation of the same displacement norm |

The evidence comparison also transplants Flash states to a same-width background span at the same within-block offset in a registered disjoint foil block. Report the actual change size for this spatial control. Construct the same-position control by rotating adjacent coordinate pairs of the Flash-minus-protected displacement, mapping `(a, b)` to `(-b, a)`. Every pair contributes zero to its inner product with the original displacement and preserves its squared norm. Check the realized norm and alignment after native BF16 rounding. Zero-dose controls and exact self replacement stay exact. Audit hook order relative to the learned adapters, every unedited row at the patched site, and the input to the next decoder block. Downstream layers run with protected attention on the modified residuals.

## Outcomes and geometry

The primary score requires a correct answer in both option orders of both the factual and changed worlds. Report the genuinely non-answer-changing source sham separately. At each depth and position compare the exact transplant with the same-position norm control and with stock protected. Report paired percentage-point changes, mean signed answer margin and normalized two-option NLL. The six position-by-depth comparisons against the equal-dose sham form the primary family. Use 20,000 paired source-component resamples with the three fits fixed. Report both pointwise intervals and simultaneous intervals from the largest absolute centered deviation in that family. The evidence-background comparison is descriptive.

For each matched row, subtract the factual residual from its changed counterpart separately in Flash and protected. Compare those two vectors within the same fitted model and same position. Pool squared norms and inner products across mirrored rows to estimate cosine, norm ratio, the amount of Flash contrast in the protected state and off-axis contrast. The answer-position comparison shares identical prompt tokens at that position across the two worlds. The evidence-position comparison includes the edited token identities. Compare the sham-edit energy to track changes when the correct answer stays fixed.

Inspect learned adapter geometry through singular spectra and effective ranks of composed query-key scoring and value-to-residual maps. Use the model's residual coordinates and report dimensionless spectra. Keep individual hidden coordinates, model weights and item activations on HPG. Relate geometric measurements to the intervention as descriptive diagnostics. The causal estimate comes from the patched protected forwards and their matched controls.
