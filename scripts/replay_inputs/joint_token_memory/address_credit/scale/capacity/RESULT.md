# Address supervision at two decoder widths

Correct address labels pass the registered held likelihood and recovery criteria at widths **192 and 288**. At 12.58 million training targets the two checkpoints reach **261.88 and 250.33 perplexity**, compared with **278.07 and 261.61** for matched NLL-only dot. The wider model's likelihood advantage over dot is uncertain after resampling training seeds. Its recovery gain remains clearly positive.

## Held FineWeb-Edu comparison

| Final training arm | Width 192 PPL | Width 192 recovery | Width 288 PPL | Width 288 recovery |
| --- | ---: | ---: | ---: | ---: |
| Correct address labels | 261.88 | 40.41% | 250.33 | 40.61% |
| NLL-only dot | 278.07 | 31.87% | 261.61 | 32.36% |
| Age-shifted labels | 274.63 | 30.50% | 268.41 | 30.72% |
| Wider lexical | 284.01 | 25.71% | 267.89 | 25.71% |
| Dense, 256 positions | 484.35 | — | 459.73 | — |
| Dense, 1,023 positions | 504.26 | — | 478.50 | — |

Recovery counts a selected correct earlier token on targets the original lexical shortlist misses, conditional on at least one causal occurrence in the full memory pool. Its denominator is **116,353** at each width and seed. Dense controls have no explicit retrieval list. All models score the same **262,144** new held targets across **1,877 source hosts**. Perplexity is the exponential of mean token loss. Each row pools three matched seeds.

| Width and reference | NLL saved | Host interval | Joint host-and-seed interval | Recovery gain |
| --- | ---: | ---: | ---: | ---: |
| 192 vs. dot | 0.05996 | [0.05784, 0.06209] | [0.04453, 0.08602] | +8.55 pp |
| 192 vs. shifted labels | 0.04753 | [0.04545, 0.04959] | [0.02729, 0.07023] | +9.91 pp |
| 288 vs. dot | 0.04409 | [0.04203, 0.04615] | [−0.00110, 0.08387] | +8.24 pp |
| 288 vs. shifted labels | 0.06974 | [0.06762, 0.07184] | [0.04570, 0.10884] | +9.89 pp |

The registered rule requires at least 0.002 nats/token, at least two recovery points, positive paired host intervals and two concordant seeds for both metrics against dot and shifted labels. All four comparisons pass. The additional joint interval answers how sensitive each decision is to retraining. The width-by-effect NLL contrasts are **−0.01587 [−0.08750, 0.03837]** against dot and **+0.02220 [−0.02489, 0.06326]** against shifted labels under joint resampling. These are unresolved width effects on the benefit of supervision.

## What changed in the model

Against NLL-only dot, the decoder with both memory reads bypassed saves **0.07357 and 0.05392 nats/token** at widths 192 and 288. The lexical increment offsets some of that gain. The final differential geometric increment is **+0.00030 [−0.00206, 0.00280]** and **−0.00007 [−0.00229, 0.00210]**. The geometric increment is the difference between the intact and lexical-only contributions, compared across the matched fits. This direct replay does not resolve a larger geometric increment over dot even when the selected list recovers more correct tokens. The aggregate reports the same-mass correct/decoy edit on the model's actual selected values with its separate denominator.

At 60 synchronized optimizer seconds, correct labels improve native loss over dot by **0.03973 [0.03017, 0.04735]** at width 192 and **0.01396 [−0.03146, 0.03930]** at width 288. Neither 20-second comparison against dot has a joint interval wholly above zero. These measurements use common optimizer-time marks on one accelerator family, excluding queue and evaluation time. The fixed-target traces report the 0, 4.19M, 8.39M and 12.58M checkpoints on the longer schedule.

## Data and controls

All 36 fits were locked before any held scoring. The memory models have 11.44M or 18.49M parameters. Dense references are within 0.2% of the same-width memory model's parameter count. Training uses **98,304** distinct documents, one causal 1,024-token window per document, and 128 supervised targets per window. Split and history guards exclude collisions with held exact 32-token prefixes at **97,615,872** audited training offsets. This finite audit cannot detect all paraphrases or every related source. Within each seed the same data order is used at both widths and across arms. Correct and shifted labels preserve age-band exposure. No checkpoint is selected on held scores.

The opened book and Federal Register cohorts each have 65,536 targets. Correct-label PPL is **323.43 and 174.53** at width 192 and **309.69 and 168.94** at width 288. The matched dot values are **347.92 and 183.45**, and **329.77 and 176.03**, respectively. These are diagnostics on known source panels. The classic capability and independent technical documentation studies have their own locks and evaluation rules.

These matched fits identify a training-objective benefit in the tested cosine-memory model family. They do not establish superiority of a nonlinear Q/K score or an improvement in a capable pretrained model. [Aggregate checkpoints, uncertainty, and compute](summary.json) · [Course figures](https://www.raulv.dev/KAM/research-archive.html#address-credit-two-widths)
