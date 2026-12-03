# The forward-KL radius for losing a required shortlist item

Given original candidate probabilities p on a fixed finite support, ask the least change in D(p‖q) that takes required candidate t out of the top k. We assume positive probabilities and equal total mass. Softmax gives positive probabilities whenever all the scores are finite. The class of q here is the full simplex. A shared parameter update can realize a smaller set of changes.

## Pool the target with the strongest rivals

Pick the k rivals with the largest original probabilities. For this set S, choose a unique m by

    m + Σ(j in S) max(0, m − p_j) = p_t.

Set q_t=m, raise every selected rival smaller than m to m, and keep all other keys fixed. Each selected rival now ties or beats the target. The equation conserves mass. Its left side is continuous, strictly increasing, zero at zero and at least p_t at p_t.

At the target the likelihood ratio p_t/q_t equals one plus the sum of the rival prices α_j=(m−p_j)_+/m. At each rival the ratio is 1−α_j. Every positive price gives an exact tie with the target. For a same-mass distribution v satisfying the selected weak inequalities, −log x ≥ 1−x gives

    D(p‖v) − D(p‖q) ≥ Σ(j in S) α_j(v_j − v_t) ≥ 0.

The first inequality is strict when v differs from q, so the fixed-set solution is unique. When a stronger original rival replaces a weaker selected rival, swapping their new probabilities if needed keeps the constraints feasible and can only reduce KL. The change is the product of their original mass difference and the log ratio of their proposed probabilities. Repeated exchange proves that the strongest original rivals attain the minimum. Tied original rivals can produce distinct global optima. These finite order-constrained likelihood and rearrangement arguments specify a retrieval robustness metric. [Order-constrained multinomial likelihood](https://doi.org/10.1093/biostatistics/5.2.291) · [Top-k preserving decisions](https://proceedings.mlr.press/v119/yang20f.html)

Strict exclusion has the same infimum. Mix arbitrarily little of a positive strict distribution into the pooled probability boundary. The KL converges to the optimum and each selected rival strictly beats the target. A stable ordinal selector lies between weak and strict exclusion and can retain a target at the boundary itself. Losing completeness requires losing just one necessary item, so the complete-support radius is the smallest radius over the required items.

## Why cutoff logit gap and probability radius are different

Only the pooled probabilities move. If their total original mass is a, their contribution is a times the KL from their original conditional probabilities to uniform. Dilution with an untouched key preserves within-group odds and multiplies KL by the dilution factor. With three keys of probabilities (1−ε−ε², ε, ε²), the target at ε has cutoff logit gap log(1/ε) at k=2. Its exclusion radius is at most ε log 2 and tends to zero. This is sensitivity of a frozen score field to arbitrary probability changes. Causal use of that row or reachability by a parameter update is a separate measurement. [Exact rational examples and entropy check](numeric/README.md)

## Replay

The standalone source compiles **26 theorems** with warnings as errors and checks standard axioms. It proves the supporting inequality and uniqueness, existence of the pool, strongest-rival exchanges, approximation with strict rankings, and exact dilution. The independent rational replay checks 8,025 fixed rival cases and 121,640 integer-grid objective comparisons. [Axiom audit](lean-audit.txt) · [Generated checks](numeric/GENERATED.safe.json)

    sh check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11
