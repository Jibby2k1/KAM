# When sharpening attention helps on familiar text and hurts on excluded text

A small change in attention temperature improved the predictions of each tiny decoder on the texts it trained on. The same rule for choosing that change made its predictions worse on excluded texts **within the same source**. Every paired seed showed the reversal for both starts and both sources. These are averages within cohorts, so individual documents can behave differently.

![Finite changes in next-token loss and the factorial decomposition](crossover.png)

## What changed?

Each model has two local causal layers, three heads per layer and width 192. We kept the model weights frozen during each edit. A head scores a key by

    z = exp(t) × (q·k / 8 − λ ‖k‖² / 16).

The dot start uses λ = 0 and radial uses λ = 1. The six t coordinates change the sharpness of the attention distributions. They do not directly rescale final vocabulary logits.

The shared training set has 4,096 windows per fit, with 1,024 ACL abstracts and 1,536 each from Reuters and BillSum. Each window has 151 tokens and provides 150 next-token targets. Four passes in batches of 32 give 512 updates. We excluded the union of the first 64 probe rows across 16 seeds from replacement. For each source independently we sampled 512 eligible original windows without replacement (PCG64 937215, Reuters first). These are A. Another 512 previously reserved calibration windows per source form B. We replaced A in place by B, holding initialization, batch positions and training budget fixed. The remaining 3,072 windows were shared. No evidence here establishes a benefit at larger scale.

The direction uses only the first 32 common probe windows for the NLL gradient g and all 64 for the next-token predictive Fisher matrix G. For a basis U we set

    v = U (Uᵀ G U)⁺ Uᵀ g
    step = −0.01 v / √(vᵀ G v).

The inverse uses a relative eigenvalue threshold of 1e−10. This fixes the local length, with approximate KL of 0.00005 nat per target. Finite predictive KL need not match exactly. We recompute the direction in each fit. The main comparison evaluates the same policy. It allows the chosen direction to change with training.

## A worked example

Let S be original minus edited NLL. Average S on AA and BB to obtain familiar savings. Average AB and BA for excluded savings, with training assignment first. For Reuters at the dot start these give +0.653 and −0.346 millinats per target. Their difference is +0.999. Switching training order and panel labels together leaves that difference unchanged. A constant advantage for either panel or either model cancels.

[All 12 registered tests](audit.csv) passed the joint rule. Each required the adjusted interval and at least 13 of 16 seeds to have the predicted sign. We used 100,000 shared paired resamples of the seeds (PCG64 937216), with linear percentile tails 0.025/12. These intervals condition on the opened documents. They cannot quantify uncertainty over new corpora. [Absolute NLL and perplexity](absolute.csv) use exponentiated mean NLL and model and panel indices 0 for A, 1 for B. Probe halves have panel index −1.

## Could the other source be responsible?

We also trained the two mixed assignments, changing one source at a time. Write D for savings on A minus savings on B for the evaluation source. Index each fit by its assignment on that source first and the other source second. The own-source contribution is (Daa + Dab − Dba − Dbb)/4. The other-source contribution is (Daa − Dab + Dba − Dbb)/4. Adding them gives the original gap (Daa − Dbb)/2. The difference of the two conditional own-source gaps measures interaction.

Contributions in millinats per token with adjusted intervals.

| Source | Start | Same source | Other source | Interaction |
|---|---|---:|---:|---:|
| Reuters | Dot | +0.995 [+0.961, +1.025] | +0.004 [-0.014, +0.023] | +0.010 [-0.037, +0.060] |
| BillSum | Dot | +0.654 [+0.623, +0.680] | +0.001 [-0.009, +0.011] | -0.014 [-0.054, +0.018] |
| Reuters | Radial | +1.074 [+1.039, +1.106] | +0.008 [-0.003, +0.022] | -0.007 [-0.032, +0.018] |
| BillSum | Radial | +0.736 [+0.718, +0.758] | +0.002 [-0.006, +0.013] | -0.003 [-0.033, +0.027] |

In all four cases the estimated gap was almost entirely associated with the training assignment of the source being evaluated. The other-source and interaction intervals include zero. Small spillovers remain possible.

[Source contributions](factor.csv) use a separate 12-contrast family for temperature with the same seed draws and adjustment. [All four assignment means](cells.csv) use Reuters and BillSum assignment order even for BillSum evaluation. This decomposition measures the consequences of substituting whole cohorts. It cannot identify an individual document’s effect or separate adding one cohort from removing another.

## Controls and limitations

* Reversing the temperature direction reversed the signs of all four mean comparisons. Cycling head coordinates within each layer and matching the original local length preserved similar gaps. The rotation retains a shared component. As an exploratory check, projecting the six settings onto a single common setting retained 77.4% of the local squared prediction change at the dot start and 82.7% at the radial start. That fraction alone cannot establish an equivalent loss effect.
* The descriptive common-step check applied each model’s direction to both fits, then averaged the two comparisons. Its four gaps changed by less than 0.005 millinat per target. This check borrows information from the other fit, so it cannot establish out-of-sample performance.
* No identical 32-token sequence crossed the training and calibration windows. Dropping every panel window sharing a contiguous 16-token span with the opposing fit retained 324 and 314 Reuters windows, but only 95 and 84 BillSum windows. The signs persisted. Short overlaps and near duplicates remain possible.
* With coordinates ordered as λ then t, the residual penalty basis stacks the identity above −Gtt⁺ Gtλ. This removes the local temperature component under G. Finite moves can extend λ beyond the starting interval. Mean excluded-text results were slightly worse in all four cells. Neither distinctness nor a win over a deteriorating control demonstrates improved pretraining.
* [Controls and overlap sensitivity](effects.csv) label temperature T and the residual penalty P. Opposite, rotated and shared steps are descriptive. Only the original T comparison on all documents uses the registered primary gate. Secondary intervals are pointwise.

## Verification and sources

The [crossover proof](Crossover.lean) and [factorial proof](Factorial.lean) cover the real-valued identities and identification limits. They do not verify training code or generalization. Run [proof.sh](proof.sh) with Lean 4.23.0 and Mathlib v4.23.0 available on LEAN_PATH. [Axiom audit](audit.log). Each original replay was checked against archived training and optimizer hashes. The primary gate was independently reconstructed. A failed serialization run of the single-source controls attempted a numeric finiteness check on text hashes. Its jobs contributed no scores. The rerun separated hash checks from numeric validation.

Sources include [Reuters-21578, Distribution 1.0](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html), Reuters Ltd. and Carnegie Group, [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f) by Kornilova and Eidelman and [2025 ACL and EMNLP abstracts](https://github.com/acl-org/acl-anthology/tree/210a43ee64016b45011ce2e965c1751ca7b20ed1/data/xml). The panels were previously examined in other studies. Only aggregate measurements are included.
