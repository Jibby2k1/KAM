# E225 · Causal check of the LAMBADA content-by-position interaction

On the 256 passages reused from E214, preserve the original tokens, positions and all four content-by-position cells. For the untouched Llama checkpoint, remove the signed factorial coefficient at every registered word-prediction coordinate. Compare it with an exact no-op and a rotation of the same edit magnitude within adjacent pairs of hidden coordinates. The applied edits run separately at the input to final RMSNorm and at layer 7 ingress. [Frozen protocol and release sequence](source/STAGE_HANDOFF.md) · [Exact edit geometry](../factorial_state_projection_lean/README.md)

At final RMSNorm input with the earlier target word present, the joint true-content, true-position cell gives the following results.

| Intervention | Exact word accuracy ↑ | Mean word NLL ↓ |
| --- | ---: | ---: |
| Exact no-op | 65.63% | 1.63346 |
| Remove the interaction | 61.72% | 1.85857 |
| Equal-size rotated edit | 65.63% | 1.64780 |

Removing the interaction raises mean joint-cell NLL by **0.21077 [0.14765, 0.27455]** relative to the rotated control and by **0.22511 [0.16332, 0.28729]** versus no-op. It costs **3.91 [1.17, 6.64]** points of exact word accuracy versus either. With the true earlier word, factorial loss interaction is **+1.39007** under no-op, **+1.37086** under rotation and **−0.46173** after projection. The projected reduction relative to the rotated control is **1.83259 [1.49752, 2.16546]** nats per word. Both registered co-primary tests and their no-op checks pass. [All crossed cells and paired intervals](receipts/aggregate.json)

At layer 7 ingress the true-center joint NLL difference is **0.00156 [−0.00445, 0.00730]**, and the interaction reduction relative to rotation is **0.01506 [−0.00299, 0.03406]**. With the earlier word replaced, the final-norm joint difference is **0.00647 [−0.02732, 0.04055]**. The comparison uses the original interaction at each site. Realized state movement is roughly 0.0033 RMS at layer 7 and 0.075 RMS near the output. The size comparison and subsequent model computations both vary with the site. The measured effect concerns the original untouched checkpoint, these target coordinates and this exploratory cohort. [Pooled BF16 gates and exact scopes](receipts/aggregate.json)

All **2,560** older likelihood and greedy score records match before source orientation. Within each site and blind center, the projection retains at most **2.41%** of interaction RMS and moves the state within **0.00451%** of the rotated control's displacement under the registered relative measure. No numeric batch misses are observed. HPG GPU **53754790** completes in **3:00**. Separate CPU grading **53755237** completes in **0:04**. [Scheduler](receipts/slurm-accounting.txt) · [Generated GPU dependency](../lambada_symmetric_edit_admission/README.md)

The standalone verifier independently recomputes point contrasts, numeric gates and decision arithmetic from the exported aggregates. It checks the registered bootstrap intervals as sealed values. Reproducing the draws from private outcomes requires separate custody.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -B verify_public.py
```
