# E604 · Minimum norm for simultaneous ConditionalQA raw margins

## Frozen scope and norms

Reuse the exact E581 and E583 custody and features through the immutable E599 source stage 26921828620168a8bbf7e0d6cdf09e1da945548645b3c44421576986f6b49a6f. The scope is the same 401 twins and 802 original raw endpoints. Only exclusive all-vs-all comparisons enter. For each q and oriented d=k_positive−k_negative, use fixed baseline b=qᵀd and score qᵀ(I+W)d. No fresh query, model, checkpoint or top-five support objective. Margin floors are exactly 0, 1/100, 1/40, 1/20, 1/10 in that order. The objective is min ‖W‖_F² over unrestricted full residuals meeting the common floor. This is distinct from the rank-conditioned E599 envelope. Floor zero permits exact ties; its optimum is the infimum of strict-positive fits if a strict full witness exists, by interpolation with that witness.

## Bounded dual proposal

For signed contrast matrices A_j=q_jd_jᵀ, deficits d_j=γ−b_j and λ_j≥0, set C(λ)=Σ_j λ_j A_j. The squared-norm lower witness is

    2 Σ_j λ_j d_j − ‖C(λ)‖_F² .

This follows by completing the square in ‖W−C(λ)‖². The optimizer proposes only multipliers. Implement the full comparison operator without a pair×feature×feature design matrix. The forward linear map forms one signed key-weighted sum per endpoint then multiplies it by the stacked query matrix. The adjoint applies the nominal residual to query rows and differences the appropriate key scores. Candidate objects remain inside the owner process.

Use binary64 L-BFGS-B on 1/2‖C(λ)‖²−λ·d with nonnegative bounds, maximum 96 objective calls per floor, limited memory 10, ftol 2^-35, gtol 2^-20, maxls 16. Start the zero-floor call from zero and warm-start later floors with the preceding lowest-objective finite iterate, or last available warm start. Collect one finite best iterate per floor. In addition use one fixed all-occurrence uniform witness and one pure positive-deficit witness per floor. Quantize every positive-mass nonnegative trial with the pinned E599 2^20 integer rule. There are at most 11 directions. A fixed 150-second proposal clock may stop other proposals, preserving previously generated candidates. Choose the maximum exact witness lower bound at each tested floor across all directions, first by fixed insertion order on ties. No reliance on solver termination or convergence.

## Independent certificate

For each exact normalized direction a≥0, use E599's integer collapse and outward contraction to bound exact S=γ−tr(C(a)) below and ‖C(a)‖² above. Literal binary64 endpoints are interpreted as rationals. For S_lo>0 and U_hi>0 choose exact rational ray scale t=S_lo/U_hi. Then λ=t a is nonnegative and the registered dual witness is at least D_lo=2t S_lo−t²U_hi=S_lo²/U_hi. The released strict norm floor is the largest nonnegative 10^-12 multiple strictly below √D_lo. For nonpositive S_lo or unavailable/zero usable energy, retain the trivial squared lower bound zero. No rank-only inference. The direct Frobenius enclosure uses no eigensolver. Discard no signed orientation and do not use historical predictive scores in optimization. Use a fixed 150-second enclosure clock and keep completed trial rows.

## Optional constructive upper

In a separately selected owner invocation, replay the exact E583 raw proposal with its original dense/CG choice, quantization and caps. Demand equality of every historical raw full-certificate field. The parent did not commit matrix bytes; record the new regeneration hash independently. Rescore every original raw endpoint's packed exclusive rows with a second exact integer calculation, without relying on the previous aggregate margin. Each endpoint minimum is min(positive)−max(negative) with its exact dyadic denominator. Require agreement with the E583 historical positive minimum and zero raw failures.

For each γ choose t=max(1,γ/m), with m the verified minimum positive raw margin. Let W_γ=t(I+W₀)−I. Verify every exact endpoint gap after scaling by t, and independently evaluate ‖W_γ‖² from both the exact dyadic matrix and the scalar quadratic. Report a conservative upward-rounded norm from exact fractions, the certified lower/upper bracket when available, and no claim the scaled witness is optimal. This construction is full width and keeps strict positivity at γ=0. Failure, timeout, or historical certificate mismatch leaves the already verified lower bounds as lower-only results. No score vectors or matrix weights are released.

The task is owner-local posthoc capacity on already sealed evidence labels. Run external 720-second whole wall and 4 GiB RSS monitors, two BLAS threads, and original 605,000-comparison/feature limits. No protected records were opened while preparing this stage. All published outputs are aggregate and committed to the original role and source hashes.
