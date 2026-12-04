# Does checkpoint motion transfer as an orthogonal map across evidence-score profiles?

Reuse the fixed HotpotQA development archive (138 families, with the original linked and unlinked strata) and independent unlinked 2Wiki archive (148 families). Use the original three fixed fits, top-four linear and SiLU arms, and updates 64, 128, 192 and 256. The 32 coordinates in a profile are evidence-versus-same-article-null rank AUCs at two answer orders, four adapter layers and four heads. Prior component and metric summaries are already known. This prospect asks a new geometry-only question on those two previously used archives. It opens no model answers, residual activations, raw source passages or additional checkpoints.

## Fit and holdout

Use the authenticated `FrozenProfiles` inputs and existing two reciprocal profile folds. For a given arm, fit and age transition, let $X_f,Y_f$ be the matched fitter-half profile matrices. Retain the fitting-half scale $s>0$ from the prior Euclidean distance analysis. Estimate both age means on the fitter half. For a held row $x$, predict its later profile by

$$
\hat y = \mu_Y+s(x-\mu_X)Q.
$$

Positive fitted $s$ leaves the polar optimizer unchanged. The centered fitting cross matrix has SVD $C=X_{f,c}^{\mathsf T}Y_{f,c}=U\Sigma V^{\mathsf T}$. The map on the retained singular pairs is $U_r V_r^{\mathsf T}$. Once these pairs are fixed, orthogonal completions have the form $Q=U_r V_r^{\mathsf T}+U_0WV_0^{\mathsf T}$. Minimizing the completion's squared Frobenius distance to identity maximizes $\operatorname{tr}(Q)$. The remaining objective is $\max_W\langle U_0^{\mathsf T}V_0,W\rangle_F$, solved by that smaller matrix's polar factor. This completion leaves an unobserved common null subspace fixed in the exact aligned case. It permits reflections because the fitted class is all orthogonal maps.

Set the nominal rank threshold at singular values strictly above $10^{-8}\sigma_1$. Evaluate the matched and transferred maps at $10^{-9}\sigma_1$ and $10^{-7}\sigma_1$ as exact prior sensitivity. Return an unresolved fit when the smallest singular value of $U_0^{\mathsf T}V_0$ is at most $10^{-8}$. A zero cross matrix gives the identity as a descriptive no-information case and cannot pass the screen. Report retained ranks and the amount of held improvement at each cutoff. The cutoff is a numerical stability convention. It carries no claimed statistical or physical rank interpretation. Near-rank uncertainty remains possible when all three numerical conventions agree.

The identity reference uses the same two fitted means and same scale. For transfer from the other arm, substitute only the other arm's $Q$ fitted on matching family ordinals at the same fit, ages and fold. This isolates reorientation and keeps the recipient's shift and scale fixed. Estimate a correspondence reference with 256 PCG64 permutations at seed 901311, shuffling the fitter later profile rows only within their original source strata. Reuse the same per-fold permutations across arms, fits and transitions within a source. Retain the true paired held rows for every comparison. Use the empirical 95th percentile with the higher order statistic at the nominal cutoff. The reference is a descriptive correspondence baseline.

## Measures and scope

The primary held quantity is $1-\mathrm{SSE}(Q)/\mathrm{SSE}(I)$, the fraction of identity model squared coordinate error removed, alongside absolute held RMS per coordinate in AUC units. An identity model with zero held error is a null ratio. Analyze 192→256 as the focus and summarize earlier transitions descriptively using the same fixed procedure.

A late cell passes the practical screening rule if the matched map reduces held identity error by at least 10% at all three cutoffs, exceeds the nominal correspondence reference 95th percentile at all three cutoffs, and all 256 reference maps have defined held comparisons. Report the number of passing cells out of 12 per source and require every cell to pass for a source-wide descriptive statement. Preserve opposite-arm error and own-minus-transferred error reduction for every cell. Both nominal opposite-arm and ranks at the sensitivity cutoffs remain descriptive. The 10% screening threshold is a fixed relative geometry convention. The two folds cover the same cohort and all checkpoint variants reuse the same families. Fixed-cell counts and permutation references carry no population confidence claim.

An own-arm reduction that also transfers supports shared coordinate reorientation under this prediction rule. A repeatable extra reduction from the own arm would describe structure tied to the fitted arm within these archives. Orthogonal alignment on score coordinates is a statistical approximation. Identifying a learned symmetry, a specific causal circuit or improved answer behavior would take separate measurements.

## Visualization and release

Use absolute held RMS against identity on a common AUC scale and a paired panel for matched-map versus opposite-arm relative held error reduction, including correspondence reference and practical line. If illustrating profiles, use both-order mean evidence-rank AUC and half the shallow-minus-deep mean across equally sized head sets. Fix the two axes for every age, arm and source, emphasize the aggregate centroid movements only, and show squared full-profile movement captured by the projection. Plot percentages of captured movement and absolute AUC changes distinctly. Release only matched cell aggregates, roster counts, archived provenance and numerical caution fields. Never export rotations, singular vectors, question identities, rows or individual fits' per-family residuals.

The core consumes an already admitted source panel with `analyze_frozen(panel)`. Call both original panels separately and attach the prospect and implementation digests in the owner wrapper.
