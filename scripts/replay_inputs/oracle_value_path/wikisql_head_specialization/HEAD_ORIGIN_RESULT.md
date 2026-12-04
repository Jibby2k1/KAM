# The recurring WikiSQL head locations were already present in untouched Llama

All three exact parent checkpoints nominate the same eight head locations as untouched Llama. After the 128-step continuation, two fits retain all eight and one retains seven. The normalized share of projected evidence-write energy in the strongest two heads falls **2.61 percentage points [−3.09, −2.18]** from parent to endpoint. Every fit and each block declines. The registered test for a five-point increase misses all three criteria. [Frozen checkpoint-origin comparison](HEAD_ORIGIN_PROTOCOL.md) · [Original geometric selection](GEOMETRY_RESULT.md)

![Parent, endpoint and shared untouched Llama concentration and total projected energy on the same WikiSQL prompts](../../../../docs/demo/media/wikisql-head-origin.png)

| State | Mean two-head energy share | Mean total projected energy | Mean source attention mass |
| --- | ---: | ---: | ---: |
| Untouched Llama, one shared baseline | 42.67% | 1.182 | 10.26% |
| Matched adapter parent | 43.15% | 1.115 | 10.14% |
| Position-diverse continuation endpoint | 40.54% | 1.365 | 11.46% |

For each family and block, the two heads come from distinct key/value groups and are chosen by their projected squared write energy in that state. The concentration statistic averages those ratios equally over families, blocks and fixed fits. The recurrent location count uses a separate nomination from each fit’s aggregate energy profile. Continuation increases total projected energy and source mass while the strongest pair carries a smaller fraction. The underlying head locations mostly persist. The untreated comparison shows that those strong locations already existed before either adapter phase. These are stock forward measurements on the same 48 development table families. They do not identify which heads are necessary for answer behavior. [Established held layer-band effect](../../../../docs/research/WIKISQL_HELD_HALF_BAND.md)

The paired interval resamples whole table families across all states and keeps the three fits fixed. The untouched model was evaluated once. The study replayed every original endpoint geometry field exactly, and the new owner grade independently reconstructs the per-family projected energy and source mass. The GPU canary `54118209`, three fit jobs `54118651`, `54118652`, `54118559` and untouched job `54118560` all completed on HiPerGator. Missing imports stopped two early canary packages before inference. One CPU staging path stopped before grading because its output shared a directory with the source bundle. The successful CPU job `54120162` fixes the path and consumes the same checksum-sealed worker inputs. The aggregate SHA-256 is `179332d67b94976504982e926d431c0a4c314e906c41297babedf65a0d698068`. [Pooled receipt](head-origin-pooled.safe.json) · [Fidelity canary](head-origin-canary.safe.json) · [Vector figure](../../../../docs/demo/media/wikisql-head-origin.pdf)
