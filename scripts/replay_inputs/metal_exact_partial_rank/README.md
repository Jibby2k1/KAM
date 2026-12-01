# Exact Metal top-128 on ready scores

The benchmark uses generated finite float32 score rows and a fixed ordinal registry. Candidates rank by descending score, then ascending ASCII identifier bytes, then original row ID. Both signs of zero tie. The Metal shader compares the input score bits using a monotone integer key, so selection adds no floating-point rounding. Any global winner must also be among its tile’s first 128 rows. The device tree or host heap then merges those ordered tile lists. Both return the same ordered row IDs as the stable CPU sort. [Published CPU partial rank](../debian_exact_partial_rank/) · [Frozen Metal protocol](protocol.json)

| Candidates | Queries per batch | Published CPU, 1 thread | Native C++, 1 thread | Metal tree, device-ready | Metal tree, host-ready |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 37,197 | 1 | 0.113 ms | 0.118 ms | 0.449 ms | 0.644 ms |
| 37,197 | 8 | 1.158 ms | 1.136 ms | 0.655 ms | 0.879 ms |
| 100,000 | 1 | 0.283 ms | 0.282 ms | 0.496 ms | 0.709 ms |
| 100,000 | 8 | 2.929 ms | 2.916 ms | 1.081 ms | 1.374 ms |
| 524,288 | 1 | 2.181 ms | 1.978 ms | 0.870 ms | 1.116 ms |
| 524,288 | 8 | 16.725 ms | 16.747 ms | 3.786 ms | 4.466 ms |

The clean single-thread comparison missed the all-shape gate. At the two supported widths, both tree routes passed the 15% paired gate for eight-query batches, and every Metal route missed at one query. The native serial replacement missed its 10% target across both supported single-query widths. An independent four-worker test reversed the supported-width batching result. [Fresh four-worker comparison](../metal_exact_partial_rank_parallel/)

CPU timings include stable tie handling and identifier lookup. Device-ready Metal starts with identical float32 score bytes already resident, synchronizes all kernels, returns winners and maps them to host IDs. Host-ready adds device allocation and score upload. The tree returns 8,192 bytes for eight queries at every width. The tile-and-heap route at the same batch size returns 303,104, 802,816, or 4,194,304 bytes at the three widths. The corresponding full score uploads are 1,190,304, 3,200,000, or 16,777,216 bytes. All displayed values are warm batch medians. Paired gate decisions use the raw blocks in the aggregate.

Both launches checked 96 adversarial ranking rows and 108 measured-panel rows per arm. The tests include intentional near ties, subnormals, signed zeros, all ties, and partial tiles. Both launches reproduced the stable order. The first possible-overlap phase contributes fidelity only. The benchmark starts after score computation and tests the supplied float32 score values. FP64 fusion and score production are outside this scope. [Both fidelity receipts, clean timings and transfer counts](../../../results/general_benchmarks_evidence_loss/ld-generated-metal-exact-top128.json.gz)

```sh
python3.11 -B scripts/replay_inputs/metal_exact_partial_rank/verify_public.py
python3.11 -B scripts/replay_inputs/metal_exact_partial_rank/replay.py --output /tmp/kam-top128-metal.json
```

Run the replay on an Apple GPU with local PyTorch 2.10.0. The wrapper uses offline settings and disables implicit fallback. It builds the original native control in temporary storage and verifies its fingerprint. It prefers the historical macOS 26.5 SDK when available. Append `--cpu-only --fixture-only` to check the exact host control with no GPU use.
