# Similar evidence ranks can conceal different native Llama writes

The linear and SiLU adapters learn similar evidence rankings, yet their **executed writes at layer 31 diverge**. Between updates 64 and 256, agreement between their full-coordinate geometry falls from **0.856 to 0.531** on 148 held unlinked 2Wiki families. The SiLU write moves **0.745 early-distance units less** than the linear write, paired 95% interval **[−0.793, −0.697]**, with the same sign in all three fits. Both arms get **339 of 444** question–fit outcomes right in both answer orders at update 256. Equal retrieval accuracy coexists with a measurable difference in representation. [Native evidence-rank comparison](../live_token_native_head_geometry/RESULT.md) · [Original held answer evaluation](../live_token_forward_geometry/TWOWIKI_NATIVE_RESULT.md)

![Fixed-axis projections of executed writes, full-space movement across checkpoints, and paired per-layer differences](../../../docs/demo/media/native-write-geometry.png)

## What is moving?

An adapter reads tokens, projects the read through its output maps, and adds the result to Llama’s residual stream. This study records the vector delivered by that last projection at the terminal prompt token. For each question we average the writes from the two answer orders to make its center. Half their difference measures the order-dependent part. The proof shows that average **squared** movement across the two views is exactly squared center movement plus squared movement of the order-dependent part. The measured quantities below are means of lengths. [Lean identities](MirroredWrite.lean) · [Axiom audit](lean-axioms.txt)

A distance unit is the RMS of the early linear between-question distances from the same layer, fit, and cohort. An observed movement of 10 units means the shift is about ten times this baseline spread. The chart uses two fixed axes chosen on the first fit’s layer-23 linear writes at update 64. Those axes retain **94.18%** of early variation, with the subsequent measurements and intervals using all 4,096 coordinates. The figure adds a larger view with the same axes after the first owner reduction showed that later density extended beyond the original window. [Analysis and fixed-axis choices](ANALYSIS.md)

| Adapter layer | Mean motion, linear | Mean motion, SiLU | Paired SiLU − linear [95% interval] |
| --- | ---: | ---: | ---: |
| 7 | 2.840 | 2.855 | +0.015 [0.006, 0.024] |
| 15 | 3.120 | 3.116 | −0.005 [−0.013, 0.004] |
| 23 | 10.413 | 10.441 | +0.028 [0.020, 0.036] |
| 31 | 10.775 | 10.031 | −0.745 [−0.793, −0.697] |

Intervals resample questions with the three fits held fixed, and are pointwise across sites. At layer 23 the difference is small relative to the total movement and changes sign across fits. At layer 31 the fitted differences are **−0.802, −0.144, and −1.288**. Its centered Gram agreement also falls in each fit, with final linear CKA **0.345, 0.918, and 0.329**. The magnitude varies considerably across seeds. The smaller linked cohort of 19 families shows the same direction for the layer-31 movement contrast, **−0.482 [−0.625, −0.334]**. [Linear CKA definition](https://proceedings.mlr.press/v97/kornblith19a.html)

The actual write profiles need larger normalized distances to connect after training. Median single-linkage merge distance rises at every site in both arms and all three fits in both cohorts. For example, on unlinked questions in layer 31 it rises from **0.199 to 0.346** for linear and **0.204 to 0.303** for SiLU. The earlier analysis of evidence **rank profiles** finds shorter merging distances after training. Different parts of the same forward pass are changing in different ways. Both results concern the measured finite graphs under their stated units.

These figures locate a difference in the late write, with no observed gain in answer accuracy on the unlinked cohort. A matched causal test would need to exchange or remove the candidate write component, preserve other computation, and show a change on independent families. The existing 2Wiki final-query evidence-withdrawal gate failed even before answer scoring, because simultaneous support and matched controls were rarely available. That result still governs the original intervention. [Causal opportunity and prior controls](../native_write_opportunity/RESULT.md)

## Verification

Three native GPU workers reproduced the original FP32 preselection scores, actual top-four indices, and final option-score words on every one of **8,016** archived views. The original fit, source and tokenizer commitments remained fixed. For each capture the native addition reproduced the executed residual words. The independent CPU reducer accepted all 24 private activation tapes before it opened the mirrored answer orientation. Only aggregated geometry was exported. The original CPU job **54299563** released aggregate SHA-256 `bd11e2fb6c1e69e7c087cd7a4fd93c87ecb04f60300cd3415f0c8eed6bc97d6d`. The display replay **54299916** reproduced every original empirical field before releasing the expanded aggregate SHA-256 `655daa19b42cda092b0d806bcc64548f9ff8b6580c584973a766db2ec92aefaa`. Both public panels show the fixed ±5-unit subwindow containing all released unlinked density bins across the eight states. [Aggregate geometry](../../../docs/demo/media/native-write-geometry.json) · [GPU capture and verified scope](PROTOCOL.md) · [Vector figure](../../../docs/demo/media/native-write-geometry.pdf)
