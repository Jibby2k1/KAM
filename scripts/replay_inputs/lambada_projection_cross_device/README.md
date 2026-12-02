# E196 · Replay isolated projection shapes on NVIDIA L4

This generated-only replay uses the E192 model, checkpoints, operators, seeds, fixed dimensions and pinned software. The original E192 GPU name remains part of the original source commitment. The first L4 job **53744045** exits at the RTX-specific runtime assertion before any projection measurement. A separately locked compatibility adapter changes only the accepted device name in the same runtime verifier and applies a 21 GiB post-run envelope. Job **53745030** completes in **0:56** on one UF DSI L4, using **15.21 GiB** peak reserved or allocated memory. [Repair scope](source/RUNTIME_ADMISSION_REPAIR.md) · [Slurm record](receipts/slurm-accounting.txt)

| Width-only stock BF16 comparison | RTX PRO 6000 changed coordinates | L4 changed coordinates | Compared coordinates |
| --- | ---: | ---: | ---: |
| Query | 0 | 4,748,256 | 15,261,696 |
| Key | 949,533 | 1,116,567 | 3,815,424 |
| Value | 2,022,618 | 2,108,415 | 3,815,424 |

Stock K differs in all 27 shape-change comparisons on both GPUs. All three fixed-width controls remain exact for Q, K and V on both GPUs. The native-physical-shape and isolated forward hooks agree for all 18 pairs on each GPU. The FP32 reference with TF32 disabled is exact across width before and after rounding on both. So width is sufficient to induce a difference in stock projections, and which projections vary depends on the device/runtime path. Kernel dispatch has yet to be traced. [L4 aggregate](receipts/generated-gpu-summary-l4.json) · [RTX aggregate and fixture](../lambada_projection_shape_audit/README.md)

For the three fixed L4 views, CUDA-event median isolated K time is **36.54–40.26 µs** at width 64 and **27.39–29.82 µs** at width 40 with stock BF16. The precast FP32 profile measures **177.79–185.79 µs** and **138.94–150.66 µs** respectively, before rounding and layout work. Separate device intervals include dispatch gaps. There is no full-model timing, natural input or end-to-end admission in the study. [Prospective comparison](source/CROSS_DEVICE_PROTOCOL.md)

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -B ../lambada_projection_shape_audit/source/summarize_projection.py --run receipts \
  --terminal-sha 7316471856c517159e1565f5e3bdbde093a20d79360220381b6bf082fc6ac961 \
  --output "$FRESH_SUMMARY"
cmp "$FRESH_SUMMARY" receipts/generated-gpu-summary-l4.json
```
