# Native Llama learns a similar evidence geometry with linear and SiLU queries

At layer 23, all four heads improve their ranking of gold evidence against matched background tokens between updates 64 and 256 on the **148 unlinked 2Wiki families**. Mean rank improves by **2.06 percentage points** with the linear query and **2.02** with SiLU. Across the 16 sites the matched mean nonlinear difference is **−0.028 points [−0.067, +0.012]**. Both arms answer **339/444** fit–family outcomes correctly in both option orders at update 256. [Frozen 2Wiki comparison and paired interval](../live_token_forward_geometry/TWOWIKI_NATIVE_RESULT.md)

![Evidence scorer head-by-layer changes and the full sixteen-dimensional connectivity trajectories](../../../docs/demo/media/native-head-geometry.png)

## How to read the geometry

Each question gives a vector with 16 coordinates. Each coordinate describes how often one adapter head ranks an annotated evidence token above a same-article control token. The top-left panels show where first-fit questions fall when averaging their earlier and later coordinates. The bottom panels show which layer and head change. Positive values mean annotated tokens move up. The third map subtracts the paired linear change from the SiLU change at the same site. Masks and the original scores are fixed across this reanalysis.

The largest unlinked paired site difference is **−0.478 points** at layer 31, slot 2. Its pointwise fixed-fit interval is **[−0.772, −0.181]**. The fit estimates are **−1.762, −0.070, +0.397 points**. This site was identified after comparing 16 locations and the sign varies across fits. It is a descriptive lead. The 19 linked families give an average matched rank change of **−0.148 [−0.276, −0.031] points** across sites. The linked cohort is small and its previously observed aggregate is driven largely by one fit.

## Connectivity before and after training

Connect two questions whenever their full 16-coordinate profiles are within radius. The curve shows the number of connected groups divided by the number of questions. Each fit uses its early linear RMS pairwise distance as the unit for all its arms and ages. The normalized median merging distance on unlinked cases falls from **0.552 to 0.522** for linear and **0.551 to 0.526** for SiLU. It falls in every fit for both arms, including the linked cohort. Both arms’ profiles therefore connect at shorter distances after training on these held cases. Single linkage can merge groups via a chain of nearby points. The computation describes finite connectivity and does not measure loops or internal activation topology.

The accompanying Lean proofs show that contracting distances can only create connections at a fixed radius, and that moving every point by at most ε preserves its old connections if the threshold is enlarged by 2ε. Applying the second statement in both directions bounds what point movement can do to a connectivity display. The empirical filtration uses all 16 coordinates and keeps the distance unit fixed within a fit. [Lean statements](Connectivity.lean) · [Compiler axiom audit](lean-axioms.txt)

The score maps concern the ranking before attention chooses any values. The separate same-weight intervention at layer 23 tests removal of the SiLU nonlinear component on the archived **HotpotQA** cohort. Its strict-retrieval effects are compatible with zero. A held 2Wiki intervention would be needed to infer causal use from these maps. [Native intervention and its scope](../../../docs/research/LIVE_TOKEN_EVEN_INTERVENTION.md)

## Verification

HPG CPU job **54298785** reopened the 24 original native score tapes in place under the pinned owner grader. The code reproduced the registered gold/null AUC and strict both-order counts in **48** fit–arm–age–cohort cells before releasing the aggregate. The replay used CPU only. Raw examples and question-level score profiles stayed on HiPerGator. [Registered geometry analysis](PROTOCOL.md) · [Checked aggregate](head-geometry.safe.json) · [Vector figure](../../../docs/demo/media/native-head-geometry.pdf)
