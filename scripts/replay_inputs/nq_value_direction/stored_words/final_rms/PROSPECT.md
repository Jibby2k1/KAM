# Terminal RMS normalization in the Natural Questions shadow readout

At small doses the previously measured witness Full-minus-Span response matched the stock likelihood derivative. At large doses the gold-logit response weakened. The registered follow-up asks how much of that gold-logit bend is present in the residual entering the final RMS normalization and how much enters through its input-dependent denominator. It uses the same 16 Natural Questions engineering articles, the same three fixed donor fits, both host layouts, witness W and editorial control C, and the same Full, Span and natural X endpoint rays. It opens no independent role.

The direct predecessor is CPU grade 54258017 with SHA-256 `69011890f908983289177a16a1b0c7b1975b966f881ce2289baafe8c3c8502ae`. Bind its exact three completed worker receipts and original protected tensor/source provenance. Replay the full original FP32 shadow and exact original stock likelihood words. Its stages use the same fixed teacher-forced target positions and the same original stock-anchored BF16-endpoint interpolation rounded once to FP32. This replay only measures stock and prior nonzero doses `1/256, 1/8, 1/2, 1`, both signs. At every measured dose verify original normalized likelihood, gold-logit and log-partition means exactly. Verify lifted native endpoint state words at unit dose. Authenticate every stock first, then unit endpoints before interior measurements. No path recalibration, new refit, BF16 interior outcome, layer probing or previously unseen source.

## Readout decomposition

For each supplied target token `y` capture the pre-normalization residual row `h_t`, the normalized row, and the original FP32 terminal logits from the same shadow forward. The captured normalized row must be exactly what the vocabulary head consumed. Use its actual frozen head row `w_y`, original RMS gain `γ`, and `ε` to compute in FP64

\[
a_t=(w_y\odot\gamma)^\top h_t,\qquad
\sigma_t=\sqrt{\operatorname{mean}(h_t^2)+\epsilon}.
\]

For the ideal real-valued readout under the represented state and weights, the exact stock-anchored identity is

\[
\frac{a_t}{\sigma_t}-\frac{a_0}{\sigma_0}
=\frac{a_t-a_0}{\sigma_0}
+a_t\left(\frac{1}{\sigma_t}-\frac{1}{\sigma_0}\right).
\]

The first term reads the changed residual through the fixed stock denominator. The second uses the current numerator and gives the remaining denominator change. This allocation follows the stated algebraic ordering. It does not identify the contributions of individual earlier blocks or an independent causal intervention on RMS normalization.

Track two measured numerical corrections separately. With `n_t` the actual represented FP32 normalized row and `ℓ_t` the observed FP32 gold logit, the terminal-norm correction is `w_yᵀ n_t−a_t/σ_t` and the vocabulary-head correction is `ℓ_t−w_yᵀ n_t`. Take each correction relative to its stock value. Require that the authentic FP32 normalized rows agree with the declared RMS formula within the predeclared tolerance `64u(1+|n_ideal|)` per coordinate, where `u` is the FP32 machine epsilon. The sum of four terms must reconstruct every actual gold-logit change to the declared FP64 arithmetic tolerance. Dispersion of the two numerical terms is checked before signed pooling. These terms account only for the final readout boundary. Rounding upstream is part of the represented pre-normalization residual and is outside this split.

## Fixed primary reports

Reduce supplied tokens equally within each layout. Take the half-difference of the two signed responses divided by `t`, then average the two registered hosts within article and fit. Use paired Full-minus-Span responses on W. Its bend is the signed secant at `t=1` minus the signed secant at `t=1/256`. The primary family consists of three estimates, the observed gold-logit bend, its fixed-stock-denominator term, and its changing-denominator term. Use one unstudentized max-absolute-error simultaneous 95% interval family with 20,000 PCG64(913931) draws, sampling the 16 articles within the two width bands and keeping all three fixed donor fits and measurements together. Report intermediate doses, C, the W−C difference, each ray including natural X, each fit, and both rounding corrections descriptively. Independently recover the previously sealed gold-logit aggregate at every measured dose, bank, fit and width. Preserve both signed contributions where they offset. This is a decomposition of known development responses. There is no new efficacy threshold, held scoring authorization, or architectural advantage claim.
