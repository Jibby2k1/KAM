# Evidence allocation during training from random decoder weights

A randomly initialized decoder trained with the imported class-mass correction reaches **31.9545 perplexity**, versus **32.0834** for a separately trained longer-count decoder. It is the only reader that clears the entire registered cold-start gate. Its six cue coefficients came from an earlier run. The learned class head starting at zero fails against its trained rotation, and matched dot and SiLU heads trail longer counts. [Prior causal allocation comparison](CUE_ALLOCATION_AND_CONTINUATION.md)

![Cold-start next-token curves on a fixed probe and final paired contrasts on all development hosts](../demo/cold-class-training.png)

## Matched ordinary training

Eight conditions use three paired seed initializations, the same word-boundary tokenizer, identical batches and ordinary next-token log loss. The decoder always receives the same short context. The memory arms also get longer authentic count history and a fixed memory mixture of 0.2. Some arms import the earlier cue weights. The learned arms use six new coefficients that start at zero, so they predict exactly like counts at initialization. Dot and SiLU use identical fixed projections and train the same number of coefficients. Class-only readers preserve each class's allocation among the tokens it can emit.

FineWeb-Edu fit and development are disjoint over 3,928 and 256 normalized hosts. Each training run visits 16,776,960 labeled target bytes over 8,192 updates, or about 7.92 million encoded tokens. The development endpoint contains 170,333 tokens, 73,343 of which have positive suffix support for the target. The left panel uses the same fixed 32-host probe at all ages. The full endpoint appears separately. [Aggregate results](COLD_CLASS_ALLOCATION_RESULTS.json) · [FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

## Endpoint results

| Training condition | Perplexity | Gain over trained longer counts |
|---|---:|---:|
| Local-only decoder | 37.7474 | −162.579 [−184.943, −140.831] |
| Longer counts | 32.0834 | |
| Transferred full cues | 31.6768 | +12.753 [+11.534, +13.953] |
| Transferred class-only cues | 31.9545 | +4.025 [+2.777, +5.286] |
| Learned class-only metadata | 32.0261 | +1.788 [+0.621, +2.973] |
| Trained rotation | 31.9164 | +5.220 [+4.086, +6.375] |
| Matched dot | 32.2305 | −4.575 [−5.161, −3.990] |
| Matched SiLU | 32.2783 | −6.058 [−6.900, −5.215] |

Gains are millinats per ordinary target. The paired 95% intervals resample hosts while keeping the three training seeds fixed. The full transferred score wins on average and loses to longer counts in one seed, so it misses the seed condition. Transferred class-only cues improve by +4.343 [+4.062, +4.626] over a count-only replay of their own checkpoint, and +5.856 [+5.464, +6.256] over the same checkpoint's rotated class edit. Its three gains versus longer counts are +4.741, +5.712 and +1.622. Learned metadata loses to its trained rotation by 3.432 [2.292, 4.524]. The learned arms show no reliable superiority over all controls.

## What changed in the decoder?

With the class correction switched off, the transferred class model's same-checkpoint gain shrinks to approximately zero relative to separately trained counts. With all memory bypassed, its local decoder is worse than the separately trained local-only model. The evidence supports a better **active memory-augmented predictor** under this training setup. Improvement to a standalone decoder and cold-start learning of the cue rule remain open. The independent RFC and astrophysics panels are a separate locked evaluation.

All 24 checkpoints and prediction receipts were independently verified. Twelve jobs wrote complete endpoints and then exited with a bookkeeping assertion caused by one seven-window batch at an epoch boundary. The other twelve used the corrected final assertion. The audit independently reconstructs batch hashes, exact target exposures and checkpoint hashes for all arms. Neither training objective nor realized exposures changed. HPG job 55231460 uses RTX 6000 GPUs, and CPU audit 55231870 completes successfully. [Audited exposure receipt](COLD_CLASS_ALLOCATION_EXPOSURE.json)

The preregistered evaluation on independent RFCs and astrophysics papers clears every registered transfer control for the frozen class-only reader. [Independent transfer](COLD_CLASS_TRANSFER.md)
