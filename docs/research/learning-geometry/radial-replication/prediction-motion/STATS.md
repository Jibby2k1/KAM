# Frozen geometry and paired comparisons

Let u and v be consecutive raw vocabulary logits, p and q their softmax distributions and d = v − u. Use natural logarithms. Compute full-vocabulary sums on each of 256 prefixes at every update. No sampled targets.

| Quantity | Definition |
|---|---|
| Forward and reverse | KL(p ‖ q), KL(q ‖ p) |
| Symmetric | Half their sum, also (q − p) · d / 2 |
| Entropy | −Σ p log p and −Σ q log q, signed change after minus before |
| Fisher old and new | Var_p(d)/2 and Var_q(d)/2 |
| Centered size | Euclidean norm of d after subtracting its unweighted vocabulary mean |
| Logarithmic mean check | For Lᵢ = (qᵢ − pᵢ)/(log qᵢ − log pᵢ) with equality limit pᵢ, verify Σ Lᵢ(dᵢ − δ)² equals the full sum of both KLs, δ = Σ Lᵢdᵢ / Σ Lᵢ |

The Fisher terms approximate the KL using the finite logit chord. They do not substitute a parameter Jacobian. Check each KL and each Fisher term against one quarter of squared centered size. For a unit vector, the categorical covariance quadratic form is bounded by its squared coordinate range divided by four, at most one half by Cauchy–Schwarz. Integrating that curvature along the straight logit chord with the first-order Taylor remainder weight gives the quarter bound for KL. Test entropy continuity, the shared pre-step-33 entropy, reversal and constant-offset invariance. Report asymmetry, absolute and signed endpoint prediction errors and symmetric error against the mean of the two endpoint quadratics.

For each step average across all fixed prefixes. Divide each KL and Fisher quantity by squared realized adaptive parameter length. Divide centered size and signed entropy change by length. Keep raw measures as well. Average the per-step quantities uniformly over 33–128 within each fit. This is a mean of ratios. A finite-step sensitivity can also change with direction, starting model, visited curvature, decay and rounding.

Predeclare J−O, V−O, L−O, J−V, J−L on mean symmetric KL and mean length-normalized symmetric KL, separately by scorer. Positive means greater movement in the first arm. Compute 100,000 paired crossed draws, PCG64 seed 56471. Independently resample six starts then four orders with replacement, retain their Cartesian product and use common draws throughout. Keep windows, prefix positions, updates and trajectories intact. Use percentile bounds .025/20 and 1−.025/20 over all 20 tests. Record a direction only when the interval excludes zero and at least five of six start margins and all four order margins agree strictly. Otherwise report unresolved. A shared finding requires that direction for each scorer. Small numbers of starts and orders limit precision. No equivalence or ratio-of-effects claim.

Check step 33 separately as a descriptive comparison at common parameters. All source and step traces, entropy and curvature diagnostics remain descriptive. Export trajectory.csv for every fit and step, source.csv for per-source paths averaged over updates, cells.csv for each fit, and tests.csv for adjusted inference. Receipts retain each position in path ordered arm, step, row, prefix length and geometry.FIELDS. Earlier predictive gains concern a different endpoint.
