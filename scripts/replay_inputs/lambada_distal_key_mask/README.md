# Causal access to the distant target word

A frozen target-word mask and an equal-width, distance-matched non-target mask select the same number of original key positions. All other processing stays fixed. In **384** held components from the separate original LAMBADA development release, masking the exact distant mention instead of the sham lowers final-word accuracy by **63.28** points for untouched Llama, **61.11** for KAM, and **60.07** for dot. [Scoring aggregate](receipts/aggregate.json) · [Source and location audit](source/README.md)

| Reader | Full word accuracy | Sham masked | Exact distant mention masked | Mention-minus-sham word NLL |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 74.74% | 72.40% | 9.11% | +6.412 |
| KAM, three fitted seeds | 73.52% | 70.40% | 9.29% | +5.944 |
| Dot, three fitted seeds | 72.31% | 69.36% | 9.29% | +5.812 |

The registered KAM-minus-dot interaction in mention-versus-sham word NLL is **+0.13223 [0.08572, 0.17727] nats per word**, with the same positive direction in all three seed pairs. This passes the 0.10-nat gate for differential sensitivity. The paired word accuracy interaction is **−1.04 [−3.73, +1.65]** points. The loss difference measures the effect of suppressing access to this mention in the fixed carrier. Full accuracy and transfer to other evidence types have their own endpoints. [Registered endpoints](gpu/PROTOCOL.md)

Every run uses identical input tokens and positions, including the recent context and previous gold-target subtokens. One or two target keys are masked in all layers. The matched sham covers another old span and can still contain useful semantic context. The native panel has zero exact normalized passage overlap with the earlier E164 test, with book, author and pretraining independence unverified. The same seven E164 reader checkpoints are reused. Published source checks contain no passages, per-case outcomes, locators, or scorer roles.

Generated probes verify that changing the masked IDs leaves the scored logits bitwise unchanged. Original source wire, positions and role keys are bound by hashes. The scoring-role file remains separate from the GPU stage and is joined only after all seven results are authenticated. Job **53736419** completed in **2 min 32 s** on one Joel RTX PRO 6000. [Generated and resource checks](receipts/timing-admission.json) · [Score seal](receipts/score-seal.json) · [Accounting](receipts/slurm-accounting.txt)

Run `python3 -B verify_public.py` to validate the released source bindings and metric arithmetic.
