# Does probability geometry predict when memory contains the next token?

## Scope and design

Exploratory study on previously opened data. No new publisher, SRON access or independent confirmation. Restore the archived age-128 decoder, its exact Adam state and the full Fisher six-weight conditional for each seed 1101–1103. Use stock outside probabilities conditioned on a miss. Only the probability of membership in the prefix-visible support may change. Recompute the earlier combined reader (code 010) to within 1e-9 nats per token for every date and seed. All controls score identical targets.

Use the sealed 256-host development collection and its existing deterministic host split. The 128 fit hosts supply the binary regression examples and all normalization constants. The 64 calibration hosts select a single multiplier separately per arm and seed from 0, .25, .5, .75 and 1 by minimum mean binary log loss, ties to the smaller multiplier. The last 64 hosts serve as an opened diagnostic only. The previous decoder and frozen readers have their own training history. This split isolates the new calibration step and cannot establish independence of the entire pipeline.

Lock all coefficients and multipliers before evaluating APNIC and DataCite. Each is scored separately. On the first batch per tape verify that two distinct constant label placeholders give identical forecasts. At every position first compute a full vector of within-support probabilities and a full vector on its complement. The binary probability weights these disjoint distributions. Hold mass fixed for empty or universal support. Verify normalization and reconstruct the complete log gain per target from binary scores alone to absolute error below 1e-10. Recheck body and optimizer fingerprints.

## Competing forecasts

Use a logistic offset equal to stock log odds z. Minimize the mean binary loss plus 1e-4 times the squared coefficient norm with damped Newton steps. Use unit-variance columns standardized on the fit hosts only apart from the intercept. Clip the predicted change to ±8 log-odds units before calibration. The original combined reader has zero change.

- Intercept only, then affine z with intercept.
- Flexible mass-only calibration with six fixed hinge knots in z plus intercept and z, and a separate twelve-knot fit for a matched 14-parameter control.
- Primary geometry regression adds six prefix statistics to the six-knot spline. They are the native event log odds, log support size, native and learned entropy within memory, total variation between these two conditional forecasts, and stock entropy outside memory. All logarithms are natural.
- Four regression shams use the identical 14-parameter feature specification. During fitting jointly permute the six statistics across different hosts inside fixed 5-percentage-point stock mass bins, leaving the offset, spline columns and labels fixed. Require at least 98% of eligible fit rows assigned to a different host, retaining other rows and reporting coverage. At selection and evaluation all shams use the true prefix features. No later or donor examples can enter a forecast.
- Diagnostic regressions add just the native event log odds or the remaining five features to the six-knot spline. These are descriptive. They cannot replace the primary arm.

## Decision

Advance the primary arm to a new study only if, on each publisher, it improves by at least 0.005 nats per total target over the original combined reader and 0.001 over each fitted control (except diagnostic regressions) in every seed, with a positive lower endpoint for each corresponding mean gain. Use 4,000 paired publication-date bootstrap draws per source, seed 91371, weighting by target count and keeping the three seeds together. Intervals describe date variation conditional on the observed models and sources. Report hit and miss gains per total token, event log loss, Brier score, decile calibration counts, mean token loss, perplexity and paired comparisons, including all negative results.

A fitted improvement measures prediction with this readout. Unknown excess risk prevents identification as conditional mutual information, and no backbone improvement can follow from this frozen intervention.
