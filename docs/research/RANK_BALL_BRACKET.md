# Bracketing the best fixed-rank dot write

Fix a dot attention row and a projection direction. Sort its legal scores in ascending order. For each consecutive pair, let $b_j$ be its score gap and let $a_j$ be the scaled earlier key minus the scaled later key. A query displacement $h$ keeps that pair in order if $a_j^\top h<b_j$ for a strict pair and $a_j^\top h=0$ for a tie. Together these conditions preserve the entire order. The lower witness uses strict inequalities and exact tie checks. For an upper bound we can relax them to $a_j^\top h\le b_j$.

For any nonnegative multipliers $\lambda_j$, linear gradient $g$, and $\|h\|_2\le\epsilon$,
$$
g^\top h
\le \epsilon\left\|g-\sum_j\lambda_j a_j\right\|_2+\sum_j\lambda_j b_j .
$$
The residual contributes by Cauchy–Schwarz and each remaining term is bounded by its adjacent-score constraint. The centered exponential remainder bounds the nonlinear contribution. This gives an upper bound on the attainable projected movement. Multipliers proposed by a numerical optimizer can only tighten the certificate when their independently computed, rational bound beats the zero-multiplier baseline.

For a lower bound, choose a direction by constrained linear optimization and scale it back on its ray until it satisfies the conservative Euclidean radius and every strict score constraint. Use exact rational rank and radius checks. Evaluate the original and perturbed normalized write with outward enclosures. This is an explicit feasible query for the mathematical dot scores on the represented bank. It does not assert preservation under a separate finite-precision kernel or solve the preregistered nearest-write objective.

A two-key binding fixture gives a feasible increase of approximately 0.00024975 and linear upper allowance of 0.00025000. A nonbinding fixture checks that the unconstrained gradient remains feasible. Lean 4.23 checks the finite sum inequality used by the upper certificate, with only standard axioms. [Lean source](RankBallSupport.lean) · [Compiler and axiom audit](RankBallSupport.audit)


## Opened SmolLM2 replay

On the same 20 rows, scalar direction and 1% query radius as the centered-bound diagnostic, all earlier endpoints reproduced exactly. The rank-aware upper certificate tightened the no-rank centered bound on all 20 rows. A verified feasible displacement improved the write on every row.

| Ratio across 20 rows | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Rank-aware upper / no-rank upper | 50.50% | 64.87% | 83.62% |
| Feasible movement / rank-aware upper | 55.86% | 80.05% | 88.87% |
| Clipped original gradient ray / best feasible movement found | <0.01% | 1.81% | 4.48% |

The unconstrained gradient ray can hit one near-tie almost immediately. Searching for a new direction inside the rank constraints recovered much larger movement on all 20 rows. The comparison uses one projected coordinate with frozen keys and values. It measures neither nearest-write optimality in the full output space nor prediction quality.


## FP32 score replay

For every opened row, round the previously certified query to FP32 and score it with the CPU PyTorch matrix-vector operation. Require the rounded query to stay in the exact radius. Require its exact dot scores to preserve the original exact order and ties. Separately require its FP32 scores to preserve the original FP32 order and ties. If the candidate fails, shrink its displacement using the fixed descending schedule 1.000, 0.999, 0.990, 0.950, 0.900, 0.750, 0.500, 0.250, 0.125, 0.062 and 0. Evaluate projected movement by applying the probability enclosure to the represented FP32 logits.

All 20 rows had a positive feasible movement under both checks. Eight needed no shrinkage, five used 99.9% of the displacement, six used 99%, and one used 95%. The FP32-logit movement retained a median 99.90% of the original mathematical witness, with a minimum of 95.07%. The original exact and FP32 ranks already differed on one row. Each preservation check therefore uses its own original row as the reference. The earlier floating diagnostic reproduced exactly.

The check covers a standalone CPU FP32 score operator. End-to-end head scoring and GPU kernel arithmetic remain separate. Lean verified the adjacent-gap sufficient inequality for given score-error bounds and the equal-error condition for ties. [Lean proof](RoundedRankMargin.lean) · [Compiler and axiom audit](RoundedRankMargin.audit)
