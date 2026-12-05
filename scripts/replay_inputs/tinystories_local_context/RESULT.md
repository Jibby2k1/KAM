# How much history did the TinyStories models need?

Three preceding bytes were enough for a simple byte-count model to beat the trained GRU across all three seeds. Eight recent bytes were enough for the GRU to recover its full-context loss to within 0.01 nats/byte on every seed. The earlier GRU advantage therefore describes a strong short-context predictor under this recipe. The comparison gives little support to attributing the advantage to long-range history on this held average.

![Byte-count prediction, loss under exact context restriction, and how that effect changes during training](../../../docs/demo/media/tiny-local-context.png)

## Prediction from local counts

The count model learns exact successor-byte frequencies from the same 4,194,304 targets as each model. It combines the current context's frequencies with the shorter suffix's distribution and uses only the saved validation windows to choose the smoothing strength and maximum context. It receives no bytes beyond each original training window, and all four model comparisons use the same 1,024 held stories.

| Predictor | Maximum context in bytes | Held NLL (nats/byte) ↓ |
| --- | ---: | ---: |
| Byte counts | 1 | 2.27816 |
| Byte counts | 2 | 1.65832 |
| Byte counts | 3 | 1.27656 |
| Byte counts | 4 | 1.09656 |
| Byte counts, validation-selected | 7 | 0.93024 |
| GRU | 128 | 1.44386 |
| Widened dot | 128 | 2.21943 |

All seeds select seven bytes, the longest candidate. Its paired gap against GRU is **−0.51362 [−0.52262, −0.50462] nats/byte** and against widened dot is **−1.28919 [−1.30846, −1.26992]**. These descriptive seed intervals condition on the fixed test sample. The count model has about 690,000 distinct successor entries at seven bytes plus its shorter backoff tables. It shows what is possible under a restricted context and matched byte exposure. Storage, computation and parameterization differ from the neural models.

## Restricting the trained models to their most recent bytes

Each prediction is recomputed from scratch on the last \(k\) bytes. Attention models retain the original absolute position of each remaining byte. A full-width replay verifies the saved output loss on each arm and seed, and synthetic fixtures check that the cropped forward ignores all earlier positions. Changes below compare the final 64 predictions in each held window against the same model's unrestricted predictions on those positions.

| Model | Change at 4 bytes | Change at 8 bytes | Change at 16 bytes |
| --- | ---: | ---: | ---: |
| Widened dot | −0.03268 | −0.03879 | −0.01282 |
| Identity KAM | −0.03863 | −0.04427 | −0.01465 |
| SiLU KAM | −0.03835 | −0.04425 | −0.01483 |
| GRU | +0.10496 | +0.00772 | +0.00066 |

Eight bytes is the smallest tested span for which the GRU's shift is within **±0.01 nats/byte for all three seeds**, with the seed gaps ranging from +0.00443 to +0.00952. Its paired interval **[+0.00064, +0.01481]** still extends beyond that margin, so the threshold is a descriptive criterion across the observed fits. Each of the three attention architectures improves at eight bytes in every seed. Its seed-level interval still crosses zero in each architecture. In all three, the average effect changes sign during training. Cutting history at 32 updates harms validation prediction by about 0.04–0.05 nats/byte, and at 1,024 it improves it by about 0.04–0.05. Removing both KAM bank gates changes late held loss by +0.00129 for identity and +0.00044 for SiLU. Intervention curves on the fixed validation cohort put the mean gate effect below 0.0013 nats/byte at every measured age for both models. The late short-context effect is shared by dot and both KAMs.

The restricted GRU result measures sufficiency for average next-byte loss on these random 129-byte windows. It does not map which words or structures the state represents. Attention truncation also changes which keys normalize a query's weights. Lower loss under truncation establishes harm from the longer-context computation in this scoring protocol, rather than identifying the source of that harm or estimating global degradation on longer language tasks. Generalization beyond TinyStories remains untested here.

## Reproduction

The [fixed design](PROTOCOL.md), [source digests](SOURCE.sha256), [count runner](ngram.py), [intervention runner](truncate.py) and [summary program](report.py) reproduce the comparison with the [original fit and held inputs](../tinystories_score_map_pretraining/RESULT.md). The [aggregate result](summary.safe.json) keeps the three seed scores and paired effects. HPG CPU job 54304224 and uf-dsi L4 jobs 54304225_0–2 all completed with exit code 0:0. The unfitted exact-count and frozen model fixtures passed, and all 12 fitted endpoint replays matched their published full-context losses within 0.00001 nats/byte. No raw corpus, count tables or model activations were exported.
