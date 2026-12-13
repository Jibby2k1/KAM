# Does the count mixture transfer, and what happens to signed training?

Freeze this protocol before inspecting any model outcomes on this panel. The earlier RFC analysis motivates two questions. Does a fixed count mixture improve prediction over both inputs on new documents? Does the advantage of allowing signed weights in training survive that mixture? Separately test whether mixing changes the loss advantage by more or less than simple halving.

## Frozen scope and reproduction

Use the 1,024 journal windows admitted by intake/PROTOCOL.md and checked by intake/audit.py. Each contributes its central 151 IDs and 150 prediction targets. The single pooled estimand uses equal work weights and holds the observed journal proportions fixed. The six sample sizes are 33, 24, 156, 114, 389 and 308 in sorted journal order. The three months are January–March 2025. This is a transfer test on new works from a previously screened metadata frame. It cannot establish a new biomedical domain, representative journals, temporal forecasting, or author independence beyond the recorded exclusions. The original per-venue eligibility study stays closed.

Repeat xpiececountmix-v1 with width 192, local three-position context, dot and radial scoring, starts 50411–50416 crossed with four orders. Reuse the 32,768 training windows and the same four passes, optimizer, learning-rate schedule and fixed final update 4,096. Compare signed training and clamped training with common clamped inference (SS-C and CC-C). Preserve each arm's original development-only inverse temperature. Count the same training windows once, reset context at each boundary, use a half-count unigram reserve, and back off using pseudo-counts twice the distinct continuation count at depths one and two, pure backoff for unseen contexts. Reuse the count development calibration with endpoint checks and 12 bisections on [0.5,2].

Use the equal arithmetic mixture of calibrated count and neural probabilities for each target, without fitting another temperature or selecting a weight. Rank across the full vocabulary with lower token ID breaking ties. Count is identical across every model cell. Require the sealed intake, training hashes at all nine checkpoints, epochs, initialization, training rows, development diagnostics and fitted temperatures to match the previous experiment. Verify the count baseline independently on the new documents. Check finite arrays, matching count predictions, the Jensen inequality and document losses from per-target probabilities within 1e−10 absolute error. Stop on a failed check. No dropped fits or score-dependent source selection.

## Contrasts and interpretation

Use calibrated NLL in nats per target, mean natural log rank and top-one accuracy as a fraction. For both scorers take the first minus the second for loss and log rank, and the reverse for accuracy. Positive favors the second predictor.

| Label | First | Second |
|---|---|---|
| neural | CC-C | SS-C |
| mixed | mixCC | mixSS |
| count-ss | count | mixSS |
| count-cc | count | mixCC |
| neural-ss | SS-C | mixSS |
| neural-cc | CC-C | mixCC |

For each metric the interaction is mixed minus neural. Also test beyond-half for NLL only, defined as mixed minus half the neural advantage. For positive target probabilities s, b and c from SS-C, CC-C and count, respectively, write G(p,c) = log cosh((log p − log c)/2). Factoring the arithmetic mixture into a geometric mean times a hyperbolic cosine gives

    −log((p+c)/2) = (−log p − log c)/2 − G(p,c).
    mixed − neural/2 = G(s,c) − G(b,c).

Check this identity per target and average it on the original target scale. Applying the nonlinear function to document-average losses would change the estimand. See proof/JointMix.lean. The gap captures disagreement in target probabilities. A positive gap difference can coexist with a negative interaction. It does not by itself imply a useful mixture or even a positive signed advantage. Each blend has an additional inference component, so gains do not imply equal resource cost.

## Paired uncertainty

Use 50,000 common Cartesian bootstrap draws with replacement, PCG64(51077). Draw int64 starts (50000,6), orders (50000,4), then month indices (50000,6,3) in row-major order. For each journal independently draw three of its three month clusters with replacement. All papers in a selected journal-month enter together, repeated according to the cluster multiplicity. Divide their weighted sum by that journal's sampled paper count, then weight each journal by its original size divided by 1,024. This retains the observed journal mix under unequal cluster sizes. Use every combination with the selected starts and orders, retaining multiplicity. Pair all comparisons and both scoring rules on identical draws. Use two-sided linear percentile limits at 0.025/44 and 1−0.025/44 across all 42 original tests plus two beyond-half tests.

These are nominal adjusted intervals conditional on the observed journals, frozen choices, and independent month resampling within each journal. There are only three months per journal and 18 journal-months overall. Calendar effects may cross journals, adjacent months may be correlated, and extreme bootstrap quantiles can be poorly calibrated. More draws cannot fix the small number of clusters. No population-level guarantee follows. Report all effects pooled, by journal, by journal-month and after deleting each journal with remaining work weights renormalized. These additional rows are descriptive, with no venue-specific pass/fail tests. Include absolute scores, perplexity from mean NLL and reciprocal rank.

## Decisions

For each original contrast require positive adjusted lower bounds for both NLL and log rank, at least 0.001 nats per target mean NLL gain, positive means for both metrics in every order and at least five common starts. Reverse signs and use upper bounds for harm. Otherwise unresolved. Apply the same rule to beyond-half using NLL alone. Separately call top-one gains or losses only with an adjusted interval excluding zero in that direction, four matching order means and at least five matching start means. Accuracy cannot rescue a failed primary decision.

A blend improves on both inputs only when it beats both the count and its corresponding neural predictor. Require both blends and both scorers to replicate the full complementarity result. Signed advantage survives only when both neural and mixed pass positively. Require both scorers for a shared finding. A negative interaction supports attenuation. Beyond-half requires its own test. An unresolved result establishes neither equality nor disappearance.

Flag each supported direction as stable to deleting one journal only when all six deletion means retain that sign in each required metric. For composite claims require stability of all constituting decisions. Deletion stability is a separate sensitivity qualifier and cannot upgrade an unresolved pooled result. Distinguish transfer to this fixed mix from generalization across venues.
