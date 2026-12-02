# E200 · Measure the logit contribution in the LAMBADA crossover

Reuse the exploratory E190 cohort of 256 passages and both earlier-word choices. The GPU records scalar reductions of the complete-vocabulary logits for the four crossed content and location conditions. For each target token, form the additive counterfactual from the first three conditions, then replace the actual joint logits with this counterfactual when computing the factorial interaction. The measured interaction equals the additive-normalization term plus the residual loss difference. [Definition and mathematical bounds](../logit_residual_bounds_lean/README.md)

With the true earlier word, the untouched Llama result is:

| Word-loss contribution | Nats per word | Paired 95% interval |
| --- | ---: | ---: |
| Observed interaction | 1.39007 | [1.09134, 1.69488] |
| Normalization under additive logits | −0.12754 | [−0.17989, −0.08227] |
| Actual-logit residual contribution | 1.51761 | [1.23515, 1.80616] |

Counterfactual versus actual joint greedy word accuracy is **40.23% versus 65.63%**. Their gold margin sign agrees at every step for **68.36%** of words. At the sham center the residual term is **0.28459 [0.16760, 0.41224]** nats per word. Neither center clears the registered 0.05-nat/token practical sufficiency check. The matched KAM-minus-dot residual interaction is **−0.13784 [−0.20692, −0.07003]** nats per word with the true center. This counterfactual specifies the three axes of the original intervention and one additive anchor. It supplies no layer or architecture attribution, and no fresh confirmation. [All aggregate losses and paired intervals](receipts/aggregate.json)

The sealed scalar likelihoods and greedy decisions match all **17,920** E190 checkpoint-by-view rows exactly before semantic roles open. The GPU and CPU jobs each complete, the latter using the independent original and new seals. No vocabulary vectors, logits, target IDs, per-row scores or source text are released. [Slurm receipts](receipts/slurm-accounting.txt) · [Protected replay handoff](overlay/STAGE_HANDOFF_E200.md)

To reconstruct the software stage, combine the [E190 source](../lambada_neighbor_crossover/README.md) under its `gpu` directory with this package's `overlay` in a fresh directory. Verify both E200 manifests there. Source inputs and native scores stay with the authorized custody host.
