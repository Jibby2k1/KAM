# E739 · Can finite fixed-key fitting recover the nonlinear write?

E729 fitted an affine score direction to the first-order nonlinear write. At the selected finite dose it jointly reproduced the post-OV write and centered terminal logits in three of 384 validation views. That result leaves whether the obstruction is the local fit, the score budget or finite fixed-key reach. This follow-up was fixed after reading the pooled E729 result. It has no next-byte labels and leaves all earlier predictive decisions unchanged.

## Matched finite read

Use the same six frozen TinyStories checkpoints, ordinary-native FP32 attention, selected block 0 head 0 and terminal query. Use the 64 existing E716 validation stories and the 128 original E720 project-held Wikipedia articles. The two corpora keep separate roles and matched denominators. No new cross-corpus conditional-likelihood claim comes from this source reuse.

At each input, form the same stock-probability orthonormal centered key score chart as E729. The nonlinear comparison is the exact represented E716-v2 residual write with its original adaptation coefficient β. Keep the original keys, values, output projection and stock probabilities. Define the target as the actual issued residual pre-OV write minus independently captured stock, propagated through the unchanged projection in FP64. With \(Q\) the retained affine chart and \(W\) the physical value plus projection, solve for a candidate
\[
 \min_{\|a\|_2\le|\beta|}
 \left\|m W^\mathsf T\left(\operatorname{softmax}(\log p+Qa)-p\right)
       -t_{\beta}\right\|_2
\]
where \(m\) is the exact represented native probability mass before normalization. Repeat with radius \(4|\beta|\) as a descriptive wider control. Always include stock as a candidate. Preserve four deterministic starts: stock, signed original affine, signed E729 tangent and a fixed signed half-budget chart axis. Use at most 32 projected updates per start and at most 12 backtracking candidates per update. Candidate acceptance uses the finite value target loss and feasibility, without terminal outputs. The same algorithm and start rules apply to both budgets. A numerical failure or an independently failed score certificate yields exact stock fallback and a recorded disposition. It does not establish unattainability.

Reconstruct the chosen affine scores from the original prepared keys and query shift, verify score RMS in the declared native probability measure and independently recompute the requested write. Issue stock, original residual, E729 tangent, finite 1× and finite 4× through the original suffix. Measure physical post-OV error, centered full-logit error, stock-Fisher logit error and route membership changes. No label-based selection, readout-based optimization, source retuning or fit to WikiText next-byte outputs occurs.

## Decision and scope

For each corpus and arm, retain all fixed source groups and compare with the residual. A reproduction succeeds when both the physical post-OV L2 error and the centered terminal logit RMS error are at most 10% of the residual's corresponding stock displacement, with nontrivial denominators above \(10^{-6}\). Joint success requires complete residual and comparator physical admission. Report separate write, centered terminal and joint counts, denominators, output movement and fixed-model scope. Report original validation E729 control reproduction and the new WikiText tangent baseline explicitly.

The primary contrast is finite 1× minus tangent joint reproduction. Give the equal-model view rate and paired whole-source-group intervals with 20,000 draws. Use PCG64 739119 for TinyStories and 739120 for WikiText. Report .025/.975 empirical intervals by corpus. Treat a gain of at least five percentage points with a lower bound above zero as a meaningful geometry improvement in the named role. The wider finite budget is a descriptive separation test, and validated constructive matches are positive evidence. Unmatched searches and chart failures are unresolved unless independently certified by a separate bound. No mathematical certificate is inferred from a nonconvex numerical stop.

All source bytes, keys, values, fitted directions, raw route data and score outputs stay on HiPerGator. Keep only independently authenticated pooled results.
