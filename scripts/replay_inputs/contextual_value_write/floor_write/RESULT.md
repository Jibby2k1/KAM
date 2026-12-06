# Writing a teacher distribution under the same pointwise loss guarantee

On the opened web validation and earlier Federal Register panels, a probability-floor projection preserves more of the frozen full-context model's advantage than a uniform mixture under the same loss cap. The projection works across the full vocabulary. It receives a causal full-context teacher or its rank-48 projected state. The ranks and inputs are the same as in the earlier oracle. These experiments measure how much useful information the write can carry if a model supplies it.

Let (p_i) be the cropped model's probability and (r_i) the proposed distribution. Keep (q_igeq e^{-0.15}p_i). The fixed mixture uses (q_i=e^{-0.15}p_i+(1-e^{-0.15})r_i). A surplus write allocates the available mass in proportion to ((r_i-e^{-0.15}p_i)_+). The KL projection uses the closest feasible distribution to (r) in the sense of (D_{mathrm{KL}}(rVert q)). It clips a common rescaling of (r) to the floor, choosing the scaling factor that makes the result sum to one. The Lean proof certifies optimality of this normalized clipped scaling. On unclipped coordinates the ratio (r_i/q_i) is constant. On clipped coordinates the ratio is smaller, and a feasible comparison distribution can only add mass there. Applying the log inequality and summing over coordinates proves the result.

| Opened panel | Teacher | NLL with uniform mixture | NLL with surplus redistribution | NLL with KL projection |
| --- | --- | ---: | ---: | ---: |
| Web validation | PCA 48 | 2.84123 | 2.82784 | 2.82527 |
| Web validation | Full width | 2.78873 | 2.75932 | 2.75494 |
| Federal Register | PCA 48 | 2.43677 | 2.40396 | 2.39448 |
| Federal Register | Full width | 2.28261 | 2.24833 | 2.24186 |

With the full teacher, the KL projection lowers likelihood loss by 0.03379 and 0.04075 nats/token relative to uniform mixing. It recovers about 90% and 90% of the gap on web and regulatory copy misses, respectively, compared with about 50% and 64% from uniform mixing. The full-context reference still leads. The PCA teacher narrows the gap as well and leaves substantial representational headroom.

There are 49,152 web-validation targets and 16,384 earlier regulatory targets. HiPerGator job 54404445 completed. The evaluator checks the probability floor, normalization, and realized KL ordering against both alternative writes on every scored target. Realized NLL and teacher-relative KL are separate measurements. [Protocol](PROTOCOL.md) · [Aggregate](result.json) · [Lean proof](ProbabilityFloorProjection.lean) · [Axiom audit](ProbabilityFloorProjection.audit)
