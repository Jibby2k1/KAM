# Anchor-angle CPU benchmark from ready embeddings

An earlier Apple M5 run measured the angular decision kernel using prepared dot products, norms, and radii. The guarded algebraic rule reduced that operator's elapsed time by about 71–72%. This follow-up starts from the original float64 query, query anchor, key difference, and key anchor arrays. It includes computing both dots and norms, packing radii, and producing the two factor decisions. The paired experiment crossed two decision kernels with two preprocessing implementations. [Prepared-statistics operator benchmark](../anchor_angle_kernel/) · [Source fixture](../anchor_uncertainty_angles/) · [Frozen raw-input protocol](protocol.json)

| Dimensions | Pairs per call | Guarded algebra time reduction, same NumPy preprocessing | Guarded algebra time reduction, same joint C++ preprocessing |
| ---: | ---: | ---: | ---: |
| 16 | 4,096 | 16.4% | 39.5% |
| 16 | 16,384 | 15.7% | 41.3% |
| 64 | 4,096 | 14.3% | 18.6% |
| 64 | 16,384 | 6.4% | 17.9% |

The prespecified NumPy condition required a median reduction of at least 10% in all four shapes. The largest 64-dimensional condition missed the threshold in all nine paired blocks. The secondary joint C++ condition met the threshold for all four shapes and in all 36 paired blocks. At fixed arcsin, switching preprocessing from NumPy to the joint C++ implementation reduced total time by 61.2–70.4%. The joint C++ pass combines dot and squared-norm accumulation for each factor and reuses a caller-provided statistics buffer.

All four arms agreed on the two factor decisions in 368,640 fresh generated pairs and 4,096 raw boundary pairs, for 745,472 checked factor decisions. Each guarded arm referred 5,120 boundary factors to its arcsin fallback and zero ordinary factors. Different floating-point reduction orders yielded a maximum absolute intermediate dot difference of 2.66e-15. The decision and timing results apply to this generated panel on one CPU with warm repeated ready-embedding inputs. They exclude embedding generation, model inference and upstream key-difference construction. [Compressed original timings and integrity commitments](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-raw-cpu.json.gz)

```sh
python3.11 -B scripts/replay_inputs/anchor_angle_raw_e2e/verify_public.py
python3.11 -B scripts/replay_inputs/anchor_angle_raw_e2e/replay.py --output /tmp/anchor-angle-raw-replay.json
```

The verifier checks frozen source hashes, both forms of the aggregate hash, paired timing arithmetic, and fidelity totals. The replay builds a temporary library from the exact locked C++ sources and runs the original benchmark with the locked generator. The historical environment used Apple clang 21, macOS 26.6, the 26.5 macOS SDK, Python 3.11 and NumPy 2.4.6. The replay prefers the registered SDK version when installed alongside the SDK reported by `xcrun` and accepts an explicit `--sdk` path. Performance is measured again on each replay. Recomputed elapsed times and results on different toolchains can vary. Native libraries are built in temporary storage and are absent from the release.
