# Evidence-score neighborhoods stabilize in both trained readers

Both top-four readers keep about **70%** of their eight nearest evidence-score neighbors between updates 64 and 128, and about **93%** between updates 192 and 256. The reference is about **5.86%** when question identities are shuffled within the linked and unlinked groups. The registered SiLU-minus-linear comparison is **+0.064 percentage points** after reference adjustment. It misses the five-point threshold and changes sign across fits. [Registered protocol](PROTOCOL.md) · [Exact aggregate](recurrence.safe.json)

![Both models retain more of the same evidence-score neighbors at later checkpoints, with little difference between their measured curves](../../../docs/demo/media/hotpot-neighbor-recurrence.png)

[Download the vector figure](../../../docs/demo/media/hotpot-neighbor-recurrence.pdf) · [Reproduce the figure](plot_neighbor_recurrence.py)

## What stayed close

Use the same **138 HotpotQA development questions** with exact author-labeled witness spans and same-article editorial controls. A question has 32 coordinates, one for each of two answer orders, four layers and four heads. Each coordinate asks how often a witness token beats a matched editorial token on the native score scale, counting a tie as half. Questions are neighbors when they have similar profiles across the fixed sites. The eight-neighbor measure compares each question with itself across ages. The randomized reference preserves each checkpoint's profiles and distances while breaking the identity correspondences across ages within each source stratum.

| Adjacent updates | Linear shares retained | SiLU shares retained | Linear reference | SiLU reference | Adjusted SiLU minus linear |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 → 128 | 69.69% | 70.02% | 5.84% | 5.85% | +0.332 pp |
| 128 → 192 | 86.14% | 86.38% | 5.86% | 5.86% | +0.242 pp |
| 192 → 256 | 93.42% | 93.03% | 5.88% | 5.87% | −0.383 pp |
| All three | 83.08% | 83.14% | 5.86% | 5.86% | **+0.064 pp** |

The paired fit differences are **−0.383**, **+0.667**, and **−0.093** points. The pooled direction agrees with **140 of 256** stratum-matched 80% family subsamples (**54.69%**), below the registered 90%. This is a finite-panel stability check. The retained relationships can coexist with changes in absolute positions, readout magnitudes or answer behavior. A shared shift or a common scale change can preserve every nearest neighbor. The result describes how relative score profiles organize across these four saved updates. Causal evidence use and long-run training behavior require separate evidence.

## When a neighborhood is locally stable

There are no exact eighth-to-ninth distance ties across **3,312** observed neighborhoods. Still, many gaps are small. If every profile can move by RMS distance at most δ, each pairwise distance can change by up to 2δ. A gap greater than 4δ certifies the same strict set of eight. This certificate applies to **2,744 of 3,312** tested neighborhoods at radius **0.0001**, **444** at **0.001**, and **zero** at **0.005**. These are chosen geometric radii and serve as perturbation sensitivity checks. [Checked distance and rank inequalities](formal/DERIVATION.md)

The HiPerGator CPU replay **54144643** completed in **18 seconds**. It authenticated 24 archived score tapes and reproduced 72 earlier per-fit, arm, age and source-stratum rank aggregates with maximum absolute difference **3.33 × 10⁻¹⁶**. The projection receipt SHA-256 is **3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31**. The aggregate SHA-256 is **a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7**. Score tapes, per-question score profiles and answer arrays stay in the original owner environment. [Authorized score projector](project_native_profiles.py) · [HiPerGator batch](recurrence.sbatch)
