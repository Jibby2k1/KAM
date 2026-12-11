# Where to add native training credit

The [one-step guard](NATIVE_LOSS_GUARD.md) never activated on its fitting batches. Direct native copy-hit supervision did help those tokens in the one-step test, while worsening native predictions outside support. The continuation below tests whether the same tradeoff appears over a matched trajectory.

All three original decoder checkpoints continue for 512 updates and 1,048,576 target bytes per cell. Each additional decoder gradient arm uses the same added token weight, allocated to copy hits, to all targets uniformly, or to copy misses. The ordinary joint-training reference receives no added native gradient. The extra term preserves the emitted forward loss and the head's direct training gradient at any fixed parameter state. It can still change the learned head indirectly by changing the decoder over time.

![The memory-assisted predictor loses little with uniform credit and loses more with either targeted allocation. The standalone decoder improves with uniform or copy-hit allocation.](../demo/native-credit-screen.png)

## Archived development

| Credit policy | Memory-assisted gain vs ordinary | Native gain vs ordinary |
|---|---:|---:|
| Copy-hit | −2.275 [−2.823, −1.713] | +6.795 [5.999, 7.625] |
| Uniform | −0.136 [−0.305, 0.035] | +4.407 [4.110, 4.712] |
| Copy-miss | -7.728 [-8.568, -6.916] | -28.485 [-29.662, -27.340] |

Values are millinats per target on 220,621 next-token targets per seed. The native copy-hit policy gains +39.758 on old copy-hit targets and loses −71.948 outside support. It beats both matched-weight controls on the protected stratum across all seeds and fails the predeclared criterion for preserving memory-assisted loss. The conditional-token component accounts for −2.212 of its −2.275 active change.

Uniform credit improves standalone prediction in all three seeds, with each active change within a half millinat of ordinary continuation. The development screen uses an existing archive. It leaves independent transfer open. All training, exposure checks and fixed-stratum evaluation completed in non-Bala RTX jobs 55238873 and 55238882.

[Per-seed contrasts, paired intervals and run receipts](NATIVE_CREDIT_TRAINING_RESULTS.json)

## Independent EIA result

Uniform credit's standalone benefit transfers to independent EIA prose. Its memory-assisted predictor loses ground in all three seeds, which fails the frozen transfer rule. Active perplexity is 22.318 for ordinary continuation and 22.369 with uniform credit.

| EIA scope | Targets per seed | Memory-assisted gain | Standalone gain |
|---|---:|---:|---:|
| All | 34,410 | −2.300 [−2.775, −1.828] | +4.941 [4.264, 5.612] |
| Copy hits | 25,865 | −3.180 [−3.620, −2.760] | +11.315 [10.472, 12.150] |
| Copy misses | 8,545 | +0.362 [−0.493, 1.200] | −14.351 [−15.262, −13.429] |

Values are millinats per target for uniform credit relative to ordinary continuation. The paired bootstrap resamples the 40 publication dates and keeps all three seeds and policies together within a date. The frozen rule requires a native gain of at least +0.500, a positive native gain in all three seeds, and a positive lower endpoint. It also requires every active seed gain and the active lower endpoint to be at least −0.500. Only the native criterion passes.

The frozen panel contains 276 windows from 40 articles. All 30 archive roles reproduce their historical identities. The original score code ran on CPU with the device as its sole change, and HiPerGator GPU array 55239784 independently replayed all three endpoints. Counts, date groups, panel hash, lock hash and gate decisions match exactly. Across all policies and strata, the largest CPU–GPU difference in a reported gain, interval endpoint or seed estimate is 0.000109 millinats per target. [Backend audit](NATIVE_CREDIT_EIA_BACKEND_AUDIT.json)

Most of the active regression is in choosing the right token within its support class. The total conditional component contributes −2.114 of the −2.300 active change. The remaining −0.186 comes from assigning probability to the support class itself. The split follows the model's exact log-loss identity and preserves the observed direction in each seed.

![Uniform credit improves memory-off loss on archived development and independent EIA. The active loss on EIA comes from the copy-hit stratum.](../demo/eia-native-credit-transfer.png)

[Paired results and targeted controls](NATIVE_CREDIT_EIA_RESULTS.json) · [Source qualification and panel hash](NATIVE_CREDIT_EIA_SEAL.json)

### Frozen decoder and support-head swap

This follow-up uses the same opened EIA panel. It crosses the two already trained decoders with their support-head coefficients. The two original endpoints reproduce the locked scores. The source tokens, copy support, copy weights and feature normalization stay fixed. Each entry is the active log-loss gain relative to the ordinary decoder with the ordinary head.

| Decoder | Ordinary head | Uniform-credit head |
|---|---:|---:|
| Ordinary | 0 | −1.323 [−1.526, −1.131] |
| Uniform credit | −1.135 [−1.511, −0.747] | −2.300 [−2.775, −1.828] |

Restoring the ordinary head on the uniform decoder recovers +1.165 [0.972, 1.368] millinats per target, about half the original loss. The restored system still misses the active transfer margin. Averaging the decoder swaps across both heads gives −1.056 in active loss gain. That combines −2.114 in conditional-token gain and +1.058 in support-membership gain. Averaging the head swaps gives −1.244, entirely in support membership. Thus the endpoint’s small **net** membership loss combines two effects with opposite signs. It does not imply that head training made only a small difference.

The head changes the probability of the support class as a whole. At a fixed decoder, it leaves the relative probabilities within each class exactly unchanged. The crossed replay checks that invariant at all three checkpoints. [All crossed cells and paired intervals](NATIVE_CREDIT_EIA_CROSSOVER.json)
