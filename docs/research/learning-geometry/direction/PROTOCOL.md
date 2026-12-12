# Can reversing the Fisher residual improve the actual word score?

Exploratory 0 → 128 checkpoint replay after the fixed-rate study. All three source panels are open. Use the existing cue-cross-v1 tapes, the three ordinary, Fisher and shuffled Fisher gate maps from cue-finite-check-v1 and the fixed cue-transport-v1 step-128 design. Keep the native prediction, memory votes, and input features unchanged. No GPU or new training trajectory. Seeds 1101, 1102 and 1103 each run on one CPU. Web diagnostic is primary. APNIC and DataCite assess portability separately.

## Direction and score

Let o and f be the deployed ordinary and Fisher logits, including the stock offset and clipped residual. Put g = sigmoid(o), w = g(1−g). On the 128 fit hosts, 109,449 positions, project f−o onto [1,o] by weighted least squares with weights w, rcond 1e−12. Remove that projection and divide by the maximum absolute training residual. A numerically degenerate residual below 1e−12 becomes identically zero. Store this transform. Later partitions use the stored transform, clipping normalized directions to [−1,1] and recording the frequency.

Compare one-parameter changes g + γwr for γ in [−1,1]. The training mean share and its moment against o stay fixed for the orthogonalized residuals only on the fit sample. There is no such constraint on new text. This intervention is on probability, not on the final logit. The positive endpoint follows the residual to first order and does not in general reconstruct the original Fisher gate. Also replay all three actual original gates.

Each of the following gets its own single scalar and identical fitting and selection procedure.

- Residual of the Fisher minus ordinary logit.
- Constant r = 1, a local intercept control.
- Centered slope r proportional to o minus its w-weighted mean, normalized as above.
- Residual of the shuffled Fisher minus ordinary logit.
- Literal shuffle of the normalized Fisher residual on fit, reprojected and renormalized. Use PCG64(731958) for the permutation and deterministic draws with replacement from the fit residual on later panels, using 731959, 731960, 731961 and 731962 for calibration, Web, APNIC and DataCite respectively. Pair row indices across model seeds. Do not use other evaluation rows to compute the control.

## Selection and decisions

With the observed target probabilities p and c in native and memory forecasts, set q=(1−g)p+gc and a=r(gc/q−g). Fit by maximizing mean log(1+γa). Check both boundaries and bisect the decreasing derivative for an interior maximum. Select zero for a flat direction. Use labels only on fit to optimize this coefficient. The 64 disjoint calibration hosts (57,173 positions) choose a shrinkage multiplier in [0, 0.25, 0.5, 0.75, 1] by maximum mean log score, favoring the smallest within 1e−13 nats. Record every fit and calibration value and final scalar before opening any source panel. **A selected zero is rejection of that intervention on calibration.** Preserve the ordinary forecast exactly. A zero or positive selected Fisher residual coefficient in any seed prevents a reversal claim. Never choose an endpoint from evaluation scores.

Report the frozen selected candidates, unshrunk residual, both fixed signs and a prespecified descriptive residual curve on 21 equally spaced points from −1 to +1. For the primary test require all three fit slopes, fitted and selected coefficients to be strictly negative, plus selected residual savings in every seed strictly positive with paired lower 95% endpoints above zero against ordinary, constant, centered slope, shuffled Fisher residual and literal shuffle. Apply the same rule to each additional source separately. If selection accepts a reversal but it does not clear those comparisons, report unresolved or adverse comparisons individually. Any controls selected at zero remain in the comparison. Do not promote a source or claim a general optimizer improvement.

Report positive gains for loss saved in millinats per total target. Split hit and miss contributions on this same denominator, report average copy shares and clipping frequency. Use PCG64(731963), 24,000 paired bootstrap draws over hosts or dates per panel carrying all three seeds and all arms together with resampled denominators. Use ordinary two-sided percentile 95% intervals as exploratory uncertainty only. Report the score slope and signed response curve without test-set optimization.
