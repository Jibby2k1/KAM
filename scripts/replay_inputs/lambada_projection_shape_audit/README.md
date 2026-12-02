# E192 · Width and arithmetic in isolated Llama projections

HiPerGator GPU job **53743086** completes in **0:50** on one RTX PRO 6000. Across three model assignments, three generated seeds and three key views, the first layer's stock BF16 K projection changes when physical width changes, including when the compared flattened row indices and input values agree. K is exact in all three fixed-width controls. All 18 independent stock forward-hook comparisons agree with the isolated operator. No natural data enter.

| Width-only projected output | Different raw coordinates | Compared coordinates | Max absolute difference |
| --- | ---: | ---: | ---: |
| Stock BF16 Q | 0 | 15,261,696 | 0 |
| Stock BF16 K | 949,533 | 3,815,424 | 0.0625 |
| Stock BF16 V | 2,022,618 | 3,815,424 | 0.001953125 |
| FP32 without TF32, then rounded Q/K/V | 0 | 22,892,544 | 0 |

The unrounded FP32 results agree as well. This localizes the E186 first observed difference to width-sensitive projection arithmetic on the tested runtime. Both stock BF16 and FP32 variants repeat each fixed shape exactly. This experiment sets aside full-depth recovery, algorithm dispatch and application latency. [Complete summary](receipts/generated-gpu-summary.json) · [Original E186 full-model diagnostic](../lambada_compaction_drift_trace/README.md)

The isolated stock K median costs **13.41–13.59 µs** at width 64 and **11.60–11.61 µs** at width 40, depending on the masked view. Precast FP32 K costs **133.66–134.07 µs** at width 64 and **68.57–69.49 µs** at width 40, before rounding or layout work. Layout-only timings and implementation controls are in the summary. Slimmer exact projection needs a direct check of the library's reduction policy or an explicit kernel with the same arithmetic in both shapes. [CUDA event scope and locked replay](source/REPLAY_E192.md)

Use Python 3.11 to replay the aggregate without model assets.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -B source/summarize_projection.py --run receipts \
  --terminal-sha 8a79e132ba78251e09bb7bce52464c08e7ca03ed3a07cc1a5e039fa53d57ac56 \
  --output "$FRESH_SUMMARY"
cmp "$FRESH_SUMMARY" receipts/generated-gpu-summary.json
```
