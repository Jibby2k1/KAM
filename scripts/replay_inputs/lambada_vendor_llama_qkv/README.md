# E230 · Compare the shared fused descriptor with stock on frozen Llama weights

The untouched layer-zero Llama input and original BF16 Q, K and V weights run on three generated carriers. The fused path concatenates the original weights once and recovers the exact E218 N6144 cuBLASLt descriptor. It uses identical descriptor bytes across M160 and M256. Both matrix layouts pass the device checks and a generated arithmetic canary over 2,555,904 coordinates. The actual stock projection route runs on the same CUDA stream. [Frozen design](source/PROTOCOL.md) · [Wider descriptor study](../lambada_vendor_shared_projection/README.md#fused-output-width-n6144)

The fused path repeats exactly and preserves its BF16 outputs between the compact and original layouts. The separate comparison with stock fails. Across the three compact carriers it changes **462,290/1,695,744** visible Q coordinates, **470/423,936** K coordinates and **1,991/423,936** V coordinates. Maximum absolute differences are **0.0625** for Q and K and **0.00048828** for V. Original-width stock also produces different retained outputs. The generated stock replacement gate fails. [Exact coordinate census](receipts/terminal.json)

| Warm CUDA interval on generated rows | Fused Q/K/V | Stock three projections |
| --- | ---: | ---: |
| Compact width 40 | 61.80–61.86 µs | 59.72–59.79 µs |
| Original width 64 | 61.89–61.96 µs | 64.77–64.85 µs |

The fused compact path is about **3.6%** slower than compact stock. It saves about **4.4%** on the original shape while using a different numerical path. Preparation includes **1.94 ms** for the one-time 48 MiB weight packing, **4.83 ms** for buffer allocation and zeroing, and **54.89 ms** for the descriptor setup and checks. The allocated workspace is **32 MiB**. Timings cover the isolated projection calls. The GPU reads generated model inputs and the registered layer weights. [Warm times and isolated setup](receipts/summary.json)

Joel job **53756278** completes in **0:40**, including independent GPU-side counts and timing verification. The terminal binds the compiled bridge digest, exact model manifest and generated-only scope. Public replay recomputes the verdict and event arithmetic from that signed terminal. [Scheduler](receipts/slurm-accounting.txt) · [GPU stage](source/STAGE_HANDOFF.md)

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -B verify_public.py
```
