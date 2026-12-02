# Exact partial CUDA graph replay on RTX PRO 6000

E246 repeats the generated E244 graph experiment with the same source code, original arithmetic and optimizer. The wrapper changes the admitted GPU to RTX PRO 6000 Blackwell Server Edition. All eight exact first loss, gradient, model and optimizer checks pass in both cells. All six timed block endpoints also retain the checked bits.

| RTX PRO 6000, generated optimizer workload | Identity attention | Key-only shaping |
| --- | ---: | ---: |
| Eager / graph host p50 per 32 updates | 121.36 / 77.14 ms | 144.10 / 86.07 ms |
| Paired median host saving | 36.40% | 40.26% |
| Favorable blocks | 6/6 | 6/6 |
| Graph capture | 71.97 ms | 70.02 ms |
| Estimated 4,883 updates, eager → graph plus capture | 18.52 → 11.84 s | 21.99 → 13.20 s |
| Exact-state and ≥5% speed gate | Pass | Pass |

The same tests on L4 produced **5.97%** and **4.91%** median savings. Each figure compares the two paths within one GPU and host assignment. The synthetic byte conversion, device transfers, static copies, gradient clipping and optimizer step are included in host time. The 4,883-update figures scale generated timing blocks and add graph capture. [Matched L4 results](../tinystories_partial_cuda_graph/README.md) · [RTX protocol and aggregate](PROTOCOL.md)

HiPerGator Joel job **53761725** completed in **15 seconds**. Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` to recompute the registered criteria from the six paired intervals and exact-state guards.
