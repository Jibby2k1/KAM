# Anchor-angle Metal benchmark from ready embeddings

The local Apple M5 pilot compared the frozen joint float64 C++ CPU implementation with a custom Metal float32 screen, tested through offline PyTorch 2.10. A separate host routine recomputes flagged factors in float64 using the original arcsin rule. Device-ready runs retain the original CPU vectors for those repairs. Both complete paths produce the packed decision bits on the host. [Pinned CPU reference](../anchor_angle_raw_e2e/) · [Protocol](protocol.json)

| Dimensions | Pairs per call | CPU, ready vectors to decisions | Metal, synchronized kernel only | Metal, device-ready to host decisions | Metal, host-ready to host decisions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16,384 | 0.2677 ms | 0.7159 ms | 1.0254 ms | 2.7125 ms |
| 16 | 65,536 | 1.0551 ms | 1.9699 ms | 2.2699 ms | 5.2951 ms |
| 64 | 16,384 | 0.8416 ms | 0.7384 ms | 1.0540 ms | 3.6297 ms |
| 64 | 65,536 | 3.3514 ms | 2.0204 ms | 2.3449 ms | 10.6331 ms |

These are median elapsed times from the clean run. Paired treatment ratios use each timing block's accompanying CPU measurement, so they can differ from ratios of the displayed medians.

| Dimensions | Pairs per call | Synchronized Metal kernel time / CPU | Device-ready Metal time / CPU | Host-ready Metal time / CPU |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16,384 | 2.674 | 3.834 | 10.134 |
| 16 | 65,536 | 1.856 | 2.137 | 5.032 |
| 64 | 16,384 | 0.870 | 1.246 | 4.261 |
| 64 | 65,536 | 0.601 | **0.701** | 3.173 |

The preregistered gate required at least 10% lower elapsed time at both 65,536-pair widths. Both complete Metal paths missed that gate. The scoped crossover was the device-ready 64-dimensional condition at 65,536 pairs. It was 29.9% faster by the paired median and passed 10% in all seven blocks. Host-ready Metal converts float64 inputs, allocates and copies device inputs, synchronizes, returns factor bytes and includes host repair. Kernel-only timings exclude return and repair and serve as a lower-cost diagnostic.

Both phases reproduced all 991,232 query/key factor decisions with zero differences, including 4,096 raw boundary pairs. The screen sent 451 ordinary and 7,172 boundary factors to CPU repair per phase. The initial phase overlapped a local CPU regression and contributes only fidelity results to this release. Exact decision parity is empirical for the frozen generated tests. SIMD reduction and compiler rounding on Metal have no proved full-domain bound here. The measurements cover one local CPU and GPU with warm repeated ready inputs. [Clean timings, phase fidelity and run context](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-metal.json.gz)

```sh
python3.11 -B scripts/replay_inputs/anchor_angle_metal/verify_public.py
python3.11 -B scripts/replay_inputs/anchor_angle_metal/replay.py --output /tmp/anchor-angle-metal-replay.json
```

The replay builds the locked CPU and repair libraries in temporary storage with the locally installed macOS SDK. It prefers SDK 26.5, accepts `--sdk` and checks the binary hashes before evaluation. Original execution used Apple clang 21 on macOS 26.6. For a local CPU repair fixture, add `--cpu-fixture-only`. The full replay requires an available Apple GPU and PyTorch 2.10.0. It disables PyTorch's implicit CPU fallback and requests fresh timing data.
