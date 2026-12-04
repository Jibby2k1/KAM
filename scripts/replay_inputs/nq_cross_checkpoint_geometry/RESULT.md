# The two query maps learn similar write directions

At update 256, linear and SiLU adapter-write displacements meet the registered cosine **0.95** reference in both recipient worlds for **48 of 48 article–fit pairs**. The original 16 engineering articles repeat across three fixed fits. The six fit-by-width mean cosines span **0.971–0.986**, with a pooled mean of **0.977**. The SiLU-to-linear norm ratio averages **0.993**. Both maps deliver similarly oriented writes at their late checkpoints. [Frozen comparison](PROSPECT.md) · [Compact aggregate](alignment.safe.json)

| What changes at the witness rows | Mean cosine | Range of fit-by-width means | Mean write size ratio |
| --- | ---: | ---: | ---: |
| Linear to SiLU at update 64 | 0.976 | 0.971–0.980 | 1.003 |
| Linear to SiLU at update 256 | 0.977 | 0.971–0.986 | 0.993 |
| Update 64 to 256, linear | 0.541 | 0.504–0.597 | 2.016 |
| Update 64 to 256, SiLU | 0.540 | 0.498–0.599 | 1.995 |

Training changes the adapter direction much more than switching query maps at a fixed age. The norm roughly doubles in both arms. Editorial passages show almost the same age drift, with pooled cosines **0.542** for linear and **0.540** for SiLU. The incoming residual's witness direction is more stable across age, with pooled cosine **0.9976** in either architecture. The angle and norm findings therefore describe local training geometry across both kinds of source rows. Evidence specificity requires a separate causal readout. [Same-dose answer response](../nq_matched_dose_behavior_development/RESULT.md) · [Figure](../../../docs/demo/media/nq-cross-checkpoint-alignment.pdf)

The up-projection values already have BF16 dtype in every native capture. The mean agreement between the pre-add donor difference and the represented outgoing witness displacement is **0.9990** across the late fit, width and arm cells. Both host crosses reproduce each original BF16 endpoint word exactly. Native addition introduces a small angular change in this panel. Because both models write in the same frozen residual coordinate system, the cosines compare their actual source-row displacements. The snapshots describe a finite segment of training. Establishing which change affects answers requires a common recipient and a matched norm.

All GPU workers stop before block 17 and the answer head. They reproduce the previous geometry decisions on all 16 articles before measuring the new directions. Raw jobs **54218668**, **54218669** and **54218583** finish in **2m34s**, **2m35s** and **2m35s** on Joel Harley's allocation. The renderer checks each of the three exact scalar receipt hashes. Two renders reproduce identical aggregate JSON, PNG and PDF. [Execution details](EXECUTION.md) · [Renderer](summarize_alignment.py)
