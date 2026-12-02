# E207 · Fixed-order BF16 projection across physical widths

The Triton kernel tiles the output and accumulates consecutive 32-channel K blocks in FP32. It converts to BF16 after the final block. Physical row count is a runtime argument. The verified PTX digests are the same across the six layout variations for each feature shape. A separate lane concatenates exact Q/K/V weights and emits all three outputs in one call.

Across **27** generated real-weight cases, both implementations give identical aligned BF16 outputs across widths and fixed-width shifts, and all aligned FP32-reference deviations are at most **0.0625**. The packed K outputs differ from stock BF16 in **4,227** coordinates and from rounded FP32 in **5,205**. Compiled-path self-parity and stock compatibility are different properties. All GPU canary and frozen placement checks pass. [Terminal and exact kernel receipts](receipts/terminal.json)

| Untouched isolated Q/K/V arm | Compact median range | Native median range |
| --- | ---: | ---: |
| Stock three projections | 60.93–61.16 µs | 65.92–65.99 µs |
| Fixed-order separate | 104.01–104.18 µs | 147.27–147.70 µs |
| Fixed-order fused | 90.30–90.45 µs | 149.03–149.24 µs |
| Precast FP32, including BF16 output conversion | 326.50–326.78 µs | 474.05–474.59 µs |

Fused compaction misses the isolated timing opportunity gate against the native stock projection. The test holds a separate **48 MiB** flattened Q/K/V copy per loaded first layer. Preparing it takes **0.63–0.71 ms**, separately from CUDA event intervals. Full-model outputs and latency remain outside this study. Job **53747554** completes in **0:55** on one RTX PRO 6000. [Scheduler](receipts/slurm-accounting.txt) · [Registered timing and arithmetic](overlay/FIXED_PROJECTION_PROTOCOL.md)

Run `python3 -B verify_public.py` to verify the signed counts and gates. Recreate the generated GPU stage by copying the unmodified [E192 source](../lambada_projection_shape_audit/README.md) and this `overlay` to a fresh staging directory. The launcher authenticates the new and inherited manifests.
