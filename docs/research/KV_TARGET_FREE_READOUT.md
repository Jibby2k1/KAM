# Can the short-context prediction tell us which memory helps?

**The short-context model is least informative where the memory choice has the most to offer.** Its top token is wrong on **48%** of the audit targets, and those targets account for **73.5%** of the potential gain from choosing the better exact record. None of the tested target-free output scores shows a resolved improvement over current-query pair attention. [Previous query-utility experiment](KV_QUERY_UTILITY.md)

![Target-free policy comparisons and the concentration of oracle gain on tokens the short-context model gets wrong](../demo/kv-target-free-readout.png)

| Target-free score | Gain over current-query pair attention (nats/token) |
| --- | ---: |
| Short-context expectation | +0.000103 [−0.000225, +0.000359] |
| Renormalized short-context top eight | +0.000008 [−0.000327, +0.000262] |
| Short-context top token | +0.000084 [−0.000132, +0.000302] |
| Short-context expectation, with a confidence guard | +0.000117 [−0.000221, +0.000360] |
| Average distribution of both branches | −0.000133 [−0.000322, +0.000058] |

These are simultaneous paired host-bootstrap intervals on **46,080** scored token-pair outcomes from **171** audit hosts. Each rule scores two fixed counterfactual predictions from the same frozen SmolLM2-1.7B query. The branches differ by one retained exact record in one later layer. Scores use both resulting predictions and form their reference distributions before consulting the true next token. The independent short-context reference expectation gains **0.000134 [−0.000095, +0.000372]** over always keeping the incumbent. Its point gain against a fair choice captures **3.3%** of the fixed per-token oracle ceiling.

## The short-context reference is less useful on its own misses

The per-token hindsight ceiling averages **0.00313 nats/token** when the short-context top token is correct and **0.00940** when it is wrong. Choosing according to the short-context top token reaches the ceiling in the first group by definition. In the second group it loses **0.00301 nats/token** relative to a fair choice. This split uses the observed target to diagnose failure. A deployable selector would have to distinguish those cases from information that exists before the answer.

Each branch scores itself favorably when its own output distribution supplies the weights. In the replay, both self-referenced expected advantages are about **0.00022 nats/token**. Lean verifies that the expected log-score advantage under the branch's own law is nonnegative for any positive normalized categorical distributions. That self-comparison does not determine which branch better predicts the real target. [Lean proof](ReadoutReference.lean) · [Axiom audit](ReadoutReference.audit)

## A signed intervention in the residual stream

At the edited layer's post-attention state, move to the midpoint of the two counterfactual residuals, then apply negative and positive quarter-strength doses along their actual difference. The rotated control perturbs that same midpoint and matches the realized BF16 norm as closely as the representation permits. Both edits run through the rest of the frozen network.

With the true token known only for scoring this intervention, the actual direction gives **+0.000741 [0.000521, 0.000966] nats/token** over the rotated direction. Its point gain captures **12.4%** of the full fixed-counterfactual ceiling. The mean applied, interval-scaled RMS is **0.02667** for the actual direction and **0.02656** for the matched rotation. The median relative norm mismatch among nonzero doses is **4.45%**. This is a finite change in a rounded nonlinear model. Lean verifies endpoint equivalence for the corresponding scaled midpoint difference on an affine response.

Non-Bala HPG arrays **55157094** and **55157366** completed the original and realized-norm-matched replays. Both reproduce the archived FP32 endpoint utilities exactly. Target-free scores and actual-direction scores also match exactly between the two replays. The result covers fixed counterfactual scoring on archived text. [Nominal direction audit](kv-target-free-readout-audit.json) · [Realized-norm-matched audit](kv-target-free-norm-matched-audit.json)
