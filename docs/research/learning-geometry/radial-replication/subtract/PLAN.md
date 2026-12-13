# Does the local correction benefit from crossing zero?

The previous panels showed a small exploratory benefit from moving away from the current token. A negative mixing coefficient does not imply a negative effective weight. Test a new publisher and new training randomness. Freeze the document manifest, code and decisions before GPU submission. No parameter selection or interim scoring decisions.

## Training and geometry

Use the same tokenizer and fixed training and development windows as the signed residual study. Six starts 49811–49816 crossed with four pairs of epoch permutation seeds 49821–49828, two passes of 32,768 windows, 9,830,400 training targets, identical schedule, final update 2048. Development calibration only. For dot and radial compare local (l), signed (s), clamped (c) and current-logit bias (b). All use the current and two preceding positions per layer. Each modification has six zero-initialized scalars. The three modified arms execute all candidate branches before selection to match dense attention work. The plain baseline does less work. Check identical starting scores within each architecture before inference.

For current weight w, gate c=tanh(s), current value x and local mean h, the signed output is h+c(x−h). Where the effective current weight w+c(1−w) is negative, the clamped variant takes the conditional mean of prior values. At the first position only the current token is visible. The bias adds a scalar to the diagonal score. Fit each independently. At each checkpoint save effective negative frequency, negative mass and displacement size per head for the signed model. Track coefficients and batch gradients. These are descriptive.

## Primary tests and decisions

Equal documents, all 150 targets per document. For each architecture compute local minus signed, clamped minus signed and bias minus signed in calibrated NLL and mean natural log rank. In each trained signed model freeze calibration and remove negative weights at one layer at a time. Compare the resulting NLL to the original, and to a sham adding the same displacement rotated by 90 degrees in paired coordinates at each head before projection. This preserves the displacement norm and affected rows. It does not preserve the norm after projection. Check exact restoration.

Twenty contrasts. Use 50,000 shared paired bootstrap draws over the Cartesian product of resampled starts, orders and documents (PCG64 49801, draw all starts then orders then documents), two-sided percentile limits with 95% family coverage target via Bonferroni. A directional comparison needs positive lower bounds for every required metric, positive means on all four orders and at least five common starts across those metrics. Reverse for harm. Otherwise unresolved.

For each scoring rule a transfer win requires both metrics over local plus at least 0.001 nats mean saving. Evidence favoring signed weights over simpler suppression additionally requires both metrics versus clamped and bias, and at least one layer where frozen removal costs more than both original and sham under the same directional criterion. No architecture-wide advantage unless both scoring rules pass. No direct radial superiority test. A failed contrast cannot establish equivalence. Treat documents as the sampling units within this one source. Dependence between related documents and publisher shifts remains outside these intervals.

## Source and sensitivity

Use 1,024 qualifying World Bank Policy Research Working Paper abstracts, one window per paper. The unit of primary document resampling is the paper. Also report a sensitivity check omitting one publication month at a time for each calibrated loss contrast. These ranges are descriptive. Keep month identifiers local.
