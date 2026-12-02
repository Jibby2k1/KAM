# E412 · Separate centered preconditioning and anchored decay

A fresh generated 2×2 compares invariant and centered diagonals under ordinary effective decay or the separately controlled anchored-offset term. All arms see the same untreated center trace. The new CPU fixture matches zero-coordinate physical storage bitwise on **144 steps** across BF16, FP32 and FP64, including five optimizer moment arrays. Separate fixtures verify that decay and centered preconditioning can each change the effective intercept. The two HPG L4 jobs are in array 53845523 under UF DSI. [Frozen plan](stage-v1/PROSPECTIVE_E412.md) · [Generated receipt](stage-v1/GENERATED_E412.safe.json) · [Exact preconditioner](../affine_preconditioner_congruence_lean/README.md) · [Effective decay](../affine_head_decay_lean/README.md)

Both L4 jobs completed. The effective-coordinate branch reproduces the zero-center reference's stored head and all five optimizer-state arrays on the first update in every seed. The owner recomputed the entire paired test output from the recorded generated held summaries, byte for byte after parsing.

| Centered diagonal versus invariant, effective decay held fixed | Factor 1 loss reduction [95% interval] | Factor 2 loss reduction [95% interval] | Late prediction nMSE harm, one-sided upper |
| --- | ---: | ---: | ---: |
| K4 bank | +0.1725 [0.0269, 0.3535] | −0.2088 [−0.4600, −0.0284] | +0.0489 |
| Widened dot | +0.1577 [0.0283, 0.3113] | −0.1857 [−0.3925, −0.0299] | +0.0421 |

The centered diagonal improves one factor and worsens the other in both architectures. The primary both-factor decision and the +0.01 causal harm bound miss. Switching the anchored decay term changes the two-factor point estimates by at most 0.0085 in any matched decay comparison. Each interaction interval crosses zero. This locates the large observed tradeoff in the centered diagonal contrast under the shared reference center. At the last measured update, applying the shared center to the invariant branch as a diagnostic relieves near opposition in every seed. The separately evolved centered branches do not exhibit that release when measured at the same untreated trace. E408's moving branch measures its own current mean, so these two geometry measurements concern different center choices.

[Bank receipt](K4-adaptive.safe.json) · [Dot receipt](T1-adaptive.safe.json) · [Receipt checksums](RESULTS.sha256)
