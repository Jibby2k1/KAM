# Skip exact zero cotangents in generated L4 training

K1's final-position classification loss passes a nonzero value gradient to a small fraction of the final expert table's selected rows. A device kernel checks every FP32 feature's magnitude bits, maps either sign of all-zero rows to an out-of-bank sentinel and keeps the original ordered fold. The candidate keeps the full stable sort, including the sentinel positions. The end-to-end clock includes zero detection, route remapping, sorting, bounds search, input staging and the full AdamW step.

Six GPU operator cases match the independent ordered reference and stock bit for bit, with ten incorrect-mask or reordered controls detected. In all 16 audited admission graph updates, the last bank has **97.9167% / 98.75%** exact zero cotangent rows at widths 48 / 80. The preceding bank is dense at both widths. The final bank's largest support has a median of roughly 38–43 retained rows. At width 48 the zero rows include negative-zero features. The isolated controls separately exercise signed zero, cancellation and the smallest subnormals.

The complete B64 timing uses two paired seeds, three eager warmups, 16 individually checked graph updates and 640 timed graph updates per arm and width. All **39** audit points per seed and width preserve logits, route order and weights, gradients, model tensors and both AdamW moments and step. The widened-dot reference passes its finite BF16 and optimizer checks.

| Seed | Width | Stock | Fixed | Skip last-bank zeros | Skip zeros in both banks | Widened dot | Paired wall savings, last only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 284003 | 48 | 2.767 | 1.910 | 1.762 | 1.772 | 1.313 | 7.80% |
| 284021 | 48 | 3.036 | 1.958 | 1.805 | 1.812 | 1.310 | 7.93% |
| 284003 | 80 | 4.332 | 2.632 | 2.421 | 2.440 | 1.869 | 7.68% |
| 284021 | 80 | 4.969 | 2.759 | 2.482 | 2.511 | 1.869 | 10.26% |

Arm columns are median wall milliseconds per complete update. Last-bank-only saves **7.68–10.26%** against fixed, and both-bank masking saves **6.54–10.17%**. Both miss the registered every-cell **10%** threshold. Last-bank-only p95 block means improve **7.77–10.79%** versus fixed, with paired median wall differences of **+0.449 to +0.609 ms** versus widened dot. The two whole-job PyTorch reserved peaks are **800 and 862 MiB** across all measured arms and audits. This run isolates the effect of value-adjoint masking on the specified generated classification objective, with the original sorting size.

UF DSI L4 admission `53781412` completes in **14 seconds**. Array `53781905` completes in **30 and 32 seconds**. The [verified combined aggregate](verified-e292-aggregate.json) preserves separate synchronized wall and device clocks and all decision inputs. The manifest covers both seed receipts, the [frozen protocol](PROSPECTIVE_E292.md), [stage archive](source-stage.tar.gz) and [replay commands](HANDOFF_E292.md). Use the exact [E265 source stage](../expert_fixed_order_long/source-stage.tar.gz) for the collector's inherited imports. The independent [Lean arithmetic model](../expert_zero_cotangent_lean/README.md) formalizes which signed-zero operations may be omitted in a stable fold. [Checksums](SHA256SUMS)
