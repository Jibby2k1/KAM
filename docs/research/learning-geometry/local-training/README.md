# When local learning agrees with the final loss

We gave the first block of a two-block language model its own next-token prediction task. Its gradients came to resemble those of the final task, even from independent output weights. Yet training the entire model on the final loss alone gave the lowest mean perplexity within each architecture on both panels. A separate first-step intervention shows how a simple formatting pattern can make early agreement look more useful than it is.

![Gradient alignment during training and excess log loss](local.png)

## What changed after 512 updates?

| Training | Dot abstracts | Paired abstracts | Dot Kubernetes | Paired Kubernetes |
|---|---:|---:|---:|---:|
| Final loss only | 255.72 | 255.60 | 411.60 | 411.80 |
| Joint, copied | 259.01 | 258.79 | 416.14 | 415.95 |
| Local, copied | 264.61 | 264.33 | 422.35 | 422.16 |
| Staged, copied | 261.34 | 261.15 | 417.63 | 417.48 |
| Joint, independent | 260.27 | 260.17 | 418.76 | 418.70 |
| Local, independent | 271.03 | 270.93 | 436.33 | 436.26 |
| Staged, independent | 266.24 | 266.15 | 429.06 | 429.00 |

Lower perplexity is better. The second architecture starts with orthogonal [paired query projections](../paired-queries/). Joint means both losses contribute to the first block. Local cuts the backward path from the final loss, while forwarding the same activations. Staged reconnects that path after update 256. Copied starts the auxiliary readout from a separate copy of the final readout. No auxiliary is used for evaluation.

* Reconnecting saved 11.15–17.81 millinats per target versus staying local. All eight panel, architecture and initialization combinations had 16/16 favorable starts and positive simultaneous lower bounds. The local and staged parameters and Adam moments matched exactly before switching.
* Copying the readout helped both staged and local training versus independent initialization. The paired saving for local dot was 23.94 [15.06, 33.35] on abstracts and 32.56 [9.22, 55.24] on Kubernetes, in millinats.
* No local or staged method cleared the rule against joint and final-only training. None of the seven matched paired-query comparisons cleared the rule against dot. Some differences are uncertain. For example joint copied dot cost 10.98 [−2.85, 23.76] on Kubernetes.
* In local dot with independent readout, mean gradient cosine rose from 0.038 to 0.735. With copied weights it started at 0.961, fell to 0.447 at update 32 and reached 0.843. At the final step both actual updates had cosine above 0.95 with a joint step from the same state. That one-step comparison cannot reconstruct the path joint training would have taken.

## A first-step intervention

![Two consecutive space tokens account for most of the one-step improvement](credit.png)

At initialization we used one batch of 32 windows to move only the first block, then measured final loss on the next 32 distinct training windows. We took a small Euclidean step of length 0.01, reversed it and restored the weights. These are controlled probes, separate from the AdamW training curves above. Each batch has 4,800 targets. The copied local direction saved 5.414 [4.628, 6.105] millinats on the next batch for dot. A direction from an independent readout saved 0.163 on average, and the final loss direction saved 5.631.

### Does the right token have to occur in the right context?

At a given position, let yᵢ be a label indicator, pᵢ its predicted probability, Jᵢ the derivative of its logit with respect to one parameter and m the batch mean label. Split the gradient before applying an optimizer.

    Σ Jᵢ(pᵢ − yᵢ) = Σ Jᵢ(pᵢ − m) + Σ Jᵢ(m − yᵢ)

The first term remains on average if we shuffle target windows across contexts. It includes the model predictions. The second term measures the effect of the actual pairing. Since Σ(m − yᵢ) = 0, subtracting any constant from every Jᵢ leaves this term unchanged. A feature with the same derivative in every context contributes nothing to it. [Four Lean checks](Pairing.lean) cover the scalar sum identities, including cancellation over all pairings. They do not verify the autodiff implementation. [Axiom audit](Pairing.log) used Lean and Mathlib 4.23.0 with warnings fatal.

We applied each component with the same multiplier as the full step. Their lengths can differ. The pairing component saved 3.419 [2.915, 3.863] millinats for dot, more than the first component's 1.996 in all 16 starts. The planned prediction that the first component would dominate failed. Finite loss effects need not sum exactly. Paired queries showed the same pattern to three decimals.

### Where the gain came from

A post hoc audit found that consecutive standalone space tokens made up 11.6% of scored positions but accounted for 5.025 of the 5.414 millinats saved, or 92.8%. This is a ratio of aggregate loss changes. Of 614,400 distinct training positions, 66,605 have this transition, all in the BillSum portion. The 1,536 BillSum windows matched original document bytes. Reuters and ACL training windows had none. Both evaluation panels had zero instances of this exact token pair. Other tokens may also encode whitespace.

Excluding every training and scoring target where either adjacent token was the standalone space ID, then recomputing the gradients, left a 0.852 millinat gain. The frequency-preserving component now saved 0.628 and the pairing component 0.224. This changes the update and the scoring population together. It is a descriptive check, not a clean estimate of the full training effect of whitespace. No evidence here establishes that spaces caused the 512-step results or that removing formatting would improve pretraining.

## Audit and limits

We trained 224 small models, two architectures × seven schedules × 16 starts. Each saw 2,457,600 target exposures over four passes with 512 updates. HPG completed 25 single-L4 allocations, 20 on Joel Harley and five on SPS, totaling 1,190 allocated GPU seconds. The separate clipping groups make this a different baseline from the earlier single-group study. Training token budgets match. Auxiliary training adds work and parameters. These previously opened panels comprise 256 abstract windows (38,400 targets) and 100 Kubernetes windows (15,000 targets). The sensitivity row in the CSV excludes 20 abstract windows with eight-token overlap. Results are exploratory.

Two implementations agreed on all 70 contrasts using 50,000 paired draws of starts and windows or 82 Kubernetes author/text groups. Simultaneous 95% intervals use Bonferroni over 70. Advancement required 0.005 nats saved per target, positive lower bound and at least 13 favorable starts on both panels. The first-step probe used 100,000 paired seed draws and a separate family of eight simultaneous intervals conditional on the training corpus. Changing seeds also changes batches. All 96 local gradient digests matched the [earlier study](../initial-alignment/). Source text and individual examples remain private.

[Training design](PLAN.md) · [Metrics](metrics.csv) · [Contrasts](gates.csv) · [Learning](learning.csv) · [First-step design](credit-plan.md) · [First-step contrasts](credit-gates.csv) · [Post hoc design](follow.md)
