# Can matching the target distribution repair confidence weighting?

Fixed after the count mixture failure and before receiving the uniform training comparison. Regardless of the uniform comparison, run a controlled test of statistical propriety versus ordinary cross-entropy. This is a new intervention on an opened RFC panel. The earlier count-weighted pilot used a different training reference, so comparisons to it are descriptive only.

## Training objectives

Let y be the observed token, p the neural distribution, u uniform over 2,046 IDs and m=(p+u)/2. Compare three rules.

* Ordinary reuses the original CC-C cross-entropy baseline.
* Proper minimizes −log m_y − mean_i log m_i. This is twice the cross-entropy between (onehot_y+u)/2 and m. The factor of two keeps the coefficient of the observed-token term unchanged relative to direct mixture training. Implement with stable log probabilities. A loss constant can be omitted. The second term distributes target mass over all tokens.
* Hybrid minimizes the arithmetic mean of ordinary and proper losses. No parameter schedule or selection. This protects an ordinary gradient path.

For a true conditional distribution q, expected proper excess is twice KL((q+u)/2 || (p+u)/2). Thus the ideal predictor is q. With a fixed uniform reference, minimizing only the observed-token term can instead bias the neural component. Propriety does not imply easier finite optimization or equal gradient scale. Weight probes record the observed-token coefficient p_y/(p_y+u_y) on the same 32 fixed training windows. They exclude the additional uniform term and any ordinary term. Original unused count inputs are carried through for data parity. Verify their perturbation cannot change these losses.

## Scope and checks

Freeze the same 32,768 training windows, four passes, 4,096 updates, AdamW schedule, width-192 clamped local three-position models, dot and radial scorers and six starts 50411–50416 crossed with four data orders. Verify original initialization, training inputs, control cells, schedules, temperatures and deployed count predictions. At the endpoint evaluate each neural predictor after development temperature fitting. Separately evaluate the same real calibrated count blend as the previous RFC experiments, 50% on each component. No score-based tuning. Check full-vocabulary ranks and Jensen bounds. Test both gradients against explicit targets and exercise production training with synthetic data before submission.

## Decisions

Use calibrated NLL per token and natural log rank as joint criteria and top-one accuracy separately. Report all three pairwise comparisons (ordinary minus proper, hybrid minus proper, ordinary minus hybrid for losses, reversed for accuracy). Positive favors the second arm. Average equally over 1,024 previously studied RFC windows of 150 targets per fit. Resample six starts, four orders and 1,024 reports independently with replacement, retaining the Cartesian product and all pairing. Use PCG64(51177), 50,000 draws, int64 row-major starts then orders then reports. Apply linear percentile endpoints at 0.025/36 and 1−0.025/36 across both scorers, both deployments, three comparisons and three metrics.

Require both lower bounds above zero, mean loss savings at least .001 nats per token, positive means in every order and at least five common starts. Reverse for harm. Accuracy requires its adjusted bound and consistent order and start signs alone. It cannot rescue a loss and rank failure. Advance pure proper training only if it beats ordinary and hybrid for both scorers in the same deployment. Report hybrid versus ordinary separately. This is exploratory. A smaller deficit against ordinary than the earlier biased comparison is insufficient to claim improvement.
