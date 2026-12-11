# Dense reads in blocks 9–16 recover fact following

On 16 opened WikiSQL families, replacing protected attention with dense attention in blocks 9–16 improved the weakest gold answer by **+0.318 logits [0.089, 0.593]**. An equal-width earlier band underperformed the nominated band by **0.489 [0.155, 0.872]** logits and an equal-width later band underperformed it by **0.330 [0.100, 0.610]**. Each comparison was positive in all three frozen readers. The exact protected and full Flash references reproduced the archived margins.

![Blocks 9–16 improve the weakest gold answer and exceed the cap on irrelevant-edit drift.](../demo/wikisql-band-reach.png)

The experiment crosses layer and query position. Both mirrored answer orders and the factual, answer-changing, and irrelevant edits are included. The nominated band reads densely either at every query position, at suffix queries starting at the question, or at an equal number of prefix queries immediately before the question. The earlier and later comparison bands are each eight blocks wide. The extra half-band uses blocks 9–12. The full-layer interventions replace the attention computation, while selective interventions use the identical previously protected output at unselected query rows.

| Reader or intervention | Weakest gold margin | All four correct | Irrelevant-edit drift |
| --- | ---: | ---: | ---: |
| Protected | 0.559 | 34/48 | 0.000 |
| Dense blocks 1–8 | 0.389 | 30/48 | 0.117 |
| Dense blocks 9–16 | 0.878 | 37/48 | 0.122 |
| Dense blocks 17–24 | 0.547 | 35/48 | 0.034 |
| Dense blocks 9–12 | 0.831 | 37/48 | 0.110 |
| Blocks 9–16, suffix only | 0.881 | 37/48 | 0.123 |
| Blocks 9–16, prefix only | 0.529 | 34/48 | 0.057 |
| Full Flash | 0.811 | 37/48 | 0.121 |

Prefix and suffix selections contain the same 20–44 query rows per family. Suffix activation gains **+0.351 [0.064, 0.730]** over prefix activation. Turning on dense attention for all queries in the middle band gains **−0.003 [−0.038, +0.028]** relative to the suffix alone. The results localize recovery to later query reads in the nominated band on these opened families. They leave equivalence to full Flash unresolved. Neither middle-band intervention meets the 0.10-logit irrelevant-edit limit. The whole-band sham drift is **0.122** and the advancement gate fails. This establishes a causal intervention effect at the tested layer positions. It leaves open which evidence-head features explain both recovery and sham drift.

The three RTX tasks in HPG **55256983** and the CPU reducer **55257036** completed without Bala GPU reservations. The paired bootstrap retains each family with all three fixed readers. The experiment uses dense attention as a reference and leaves latency, training and source-disjoint generalization outside the comparison. [Numerical decision](wikisql-band-reach.json)

A follow-up keeps token identity and protected block routes fixed while exchanging two contextual occurrences. The float32-corrected evidence swaps move margins more than background swaps, with a smaller effect than the registered 0.05-logit threshold. The question-aware ranking probe misses both controls. [Occurrence geometry, precision and addressability](WIKISQL_OCCURRENCE_GEOMETRY.md)

The omitted-value decomposition reconstructs the dense suffix gain at fixed protected routes. On the same development families, removing the omitted evidence term from the complete restoration costs 0.232 logits of weakest margin. The matched-dose controls measure whether the value direction or simply the importance of omitted mass accounts for this effect. [Restoration, controls and ordinary language likelihood](OMITTED_EVIDENCE_VALUES.md)
