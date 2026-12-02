# Restricted BF16 choice projection on L4 and RTX PRO 6000

An explicit A/B/C/D prompt uses two to four output-head rows. We prepacked those same rows from the pinned Llama 3 8B Instruct head into either a contiguous matrix or a 128-row matrix padded with zeros. The reference computed the full BF16 vocabulary and gathered the same requested logits. Only generated hidden states enter this study. The benchmark continuation readout still uses its full vocabulary normalization. [Registered protocol](PROSPECTIVE_E355.md)

| Device, 8 inputs and 3 candidates | Full vocabulary | Contiguous 3 rows | Padded 128 rows |
| --- | ---: | ---: | ---: |
| L4 | 4,187.92 μs | 13.13 μs | 17.96 μs |
| RTX PRO 6000 | 694.51 μs | 9.29 μs | 12.82 μs |

These are median synchronized wall times for the projection and extraction alone. The aggregate separates the one-time pack cost, event clocks and timings at each batch size. Across 3,159 generated candidate values per method and device, the contiguous projection changes **857** BF16 values on each GPU. The padded version changes **749** on L4 and **730** on RTX. The maximum absolute logit change is **0.0625**. Stock repeats agree exactly. All tested winners and top-tie sets agree in the registered original and reversed orders. Neither optimized path qualifies for native use because the registered gate requires exact candidate-logit bits.

The NVIDIA L4 and RTX PRO 6000 jobs are HiPerGator 53814685 and 53814686. Both completed. The [L4 receipt](l4-v1.safe.json.gz) and [RTX receipt](rtx-v1.safe.json.gz) have uncompressed SHA-256 values ba46b4d4b515d06a4c9316ff5e176b002b3bcb08e83dc4e019ce9ee51c843633 and a5701fa0292dba65684bb6a5cecc8cd6ebda9bc4e8e905902c564e6cfc7a8007. The generated CPU check passed seven tests. [Replay commands](HANDOFF_E355.md) · [Immutable manifest](E355_STAGE_v1.sha256)
