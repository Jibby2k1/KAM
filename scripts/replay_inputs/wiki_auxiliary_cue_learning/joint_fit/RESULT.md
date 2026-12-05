# Joint memory training improves early prediction, then the fixed gate catches up

Joint training with a real older-word cache improves **early** next-byte learning with widened dot, identity KAM, and SiLU KAM. At the final checkpoint the widened-dot model still beats ordinary training with ordinary prediction, **1.76940 versus 1.78563 nats per byte**. Applying a calibrated gate to the ordinarily trained model reaches **1.77093**. That leaves **0.00153 [−0.00464, +0.00769] nats per byte** attributable to joint training relative to this stronger comparator. The registered 0.003 floor, all-positive seed requirement, and seed-interval gate all fail. [Registered design](PROTOCOL.md) · [Learning, matched gain, and gate weights](../../../../docs/demo/media/wiki-joint-cache-learning.png)

| Final widened dot on the new holdout | NLL↓ |
| --- | ---: |
| Ordinary pretraining, native read | 1.78563 |
| Ordinary pretraining, fixed count gate | 1.77093 |
| Joint training, real cache | **1.76940** |
| Joint training, scored with its cache switched off | 1.78460 |
| Joint training, real gate with its cache letters rotated at evaluation | 1.80200 |
| Joint training with rotated cache throughout | 1.78548 |

The scores use **262,144 ordinary next bytes from 128 new WikiText article components**. Source qualification checks normalized article components and the registered old roles. It verifies all 2,048 exact windows of the earlier cache test and excludes the 129 components containing them. All 27 fits start with identical predictions within each score map and use 16,777,216 ordinary training labels. The gate gets only prefix features in use. Only the reported auxiliary decompositions use the identity of the actual held byte. The fixed gate was calibrated before this study and is applied to the usual predictor at all ages.

## What changes during training?

Relative to an ordinarily trained model with the fixed gate, joint training gains **0.02829 [+0.00853, +0.04806]** at 64 updates and **0.00709 [+0.00600, +0.00818]** at 256. At initialization the fixed gate already helps, while all trainable gates have weight zero. At 1,024 updates the gain is **0.00012 [−0.00127, +0.00151]**. The early estimates are descriptive across scheduled checkpoints. At the final age, the separate fixed-seed whole-article interval is **[+0.00017, +0.00287]**. The seed interval captures a different source of uncertainty and is the one required by the registered decision.

Switching the learned gate off during held scoring still leaves the jointly trained widened-dot predictor **0.04939 [0.02780, 0.07098] nats per byte** ahead at 64 updates and **0.01894 [0.01754, 0.02034]** ahead at 256. At the final checkpoint the estimate drops to **0.00103 [−0.00529, +0.00735]**. The gate affected how the backbone learned in the early run. Its final native prediction benefit is uncertain.

Rotating the letters at frozen jointly trained weights increases final loss **0.03259 [0.03197, 0.03322]**. Training with rotated letters largely suppresses the gate and trails correct joint training by **0.01608 [0.00925, 0.02290]**. The gate naturally assigns higher mass when a long partial word leaves a single proposal, with all three widened-dot seeds reaching the 0.75 ceiling for one-proposal prefixes of four or more letters. The improvement is concentrated where the cache has a useful literal candidate. On nonletters the joint model loses **0.00641 nats per target byte** relative to ordinary native prediction.

Identity and SiLU KAM show the same broad trajectory. Their final joint gains above their own fixed-gate controls are **0.00032 [−0.00478,+0.00542]** and **0.00108 [−0.00378,+0.00595]**. The publisher secondary role also gives small final increments. These finite-run results support a causal role for explicit literal retrieval and an early learning effect. They leave a durable advantage over an effective fixed gate and a benefit specific to Q/K nonlinearity unresolved. [Probability-mixture bounds](../ordinary_cache/CacheMixture.lean)

## Reproduction

HiPerGator CPU job **54314367** sealed the evaluation articles and array **54314368** made four matched training feature sets. L4 job **54314530** passed the zero-weight, gradient and probability-floor fixture. Fit array **54314531** and all nine held jobs in **54314532** completed successfully on UF DSI L4, with no Bala reservation. Held calculation required all fit groups to succeed. Use `PYTHONPATH=. python joint_fit/joint_report.py joint_fit/rows.safe.json.gz replay.json` from the parent study. Then run `python joint_fit/joint_plot.py replay.json figure.png`. The [aggregate archive](rows.safe.json.gz) includes the source comparison pins, held per-article aggregates, and the matched fit receipts. The raw text, exact held article identities, and trained weights stay with the original HPG run.
