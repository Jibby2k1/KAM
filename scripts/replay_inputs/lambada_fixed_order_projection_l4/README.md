# E211 · Replicate the fixed-order projection on an NVIDIA L4

The E207 shape experiment runs unchanged on an exact NVIDIA L4 with a separate 21 GiB cap and the same software, weights, generated inputs and tiling. Both fixed-order lanes give bitwise identical aligned results across the six layouts in all **27** cases. Maximum deviation from rounded FP32 is at most **0.0625**. These are within-device claims.

| Isolated untouched Q/K/V arm | RTX PRO 6000 compact | L4 compact | L4 original width |
| --- | ---: | ---: | ---: |
| Stock three projections | 60.93–61.16 µs | 236.99–251.91 µs | 315.14–323.14 µs |
| Fixed-order separate | 104.01–104.18 µs | 509.75–526.21 µs | 772.74–795.33 µs |
| Fixed-order fused | 90.30–90.45 µs | 480.77–493.76 µs | 741.06–773.06 µs |

The compact fused path misses the isolated timing gate on both devices. The L4 compact fused K output differs from stock in **599,979** coordinates and from rounded FP32 in **7,038** of the **3,815,424** aligned elements. Separate and fused projections are equal for the measured active layouts. The fixed-runtime check does not establish cross-device bitwise equality or full-reader fidelity. HPG job **53748107** completes in **1:05**, with **15.28 GiB** peak memory under its separate envelope. [GitHub RTX measurements](../lambada_fixed_order_projection/README.md) · [L4 scheduler](receipts/slurm-accounting.txt) · [L4 terminal](receipts/terminal.json)

Replay combines the [E192 base source](../lambada_projection_shape_audit/README.md), the E207 `overlay` and the E211 `overlay` in a fresh directory. The launcher checks the frozen manifests and substitutes only the registered GPU identity in the inherited runtime check. [Fixed geometry and hardware admission](overlay/CROSS_DEVICE_FIXED_PROJECTION.md)

Run `python3 -B verify_public.py` to authenticate the public results and verify both timing and numerical decisions.
