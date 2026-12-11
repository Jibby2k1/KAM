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
