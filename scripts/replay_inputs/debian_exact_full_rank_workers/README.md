# Exact CPU request parallelism on signed Debian development banks

This replay uses the same signed opaque candidate banks, cached float32 candidate vectors, GTR encoder and lexical scorer as the earlier exact ranking audit. It locks 16 fresh requests per cutoff before scoring. Their query cues are disjoint from both prior timed panels and from each other. The protected inputs and outputs stay in restricted storage. The release contains aggregate timings, ordered parity counts and artifact commitments. [Previous signed-development audit](../debian_exact_partial_rank/) · [New protocol](protocol.json)

| Candidates | Batch | Published exact partial | Native serial | Four workers on final selector only | Four workers across requests |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 37,375 | 1 | 137.685 ms | 137.346 ms |  |  |
| 37,375 | 8 | 138.169 ms | 138.422 ms | 136.133 ms | **68.099 ms** |
| 37,378 | 1 | 139.548 ms | 139.101 ms |  |  |
| 37,378 | 8 | 140.983 ms | 138.294 ms | 136.194 ms | **70.065 ms** |

The table reports median wall time over 16 requests after query encoding. Each full-stage path computes singleton-shaped FP32 query scores, the frozen lexical and dense base orders, lexical-first FP64 reciprocal rank fusion, and the ordered top-128 IDs. It returns both the dense and hybrid top 128. All paths reproduced both orders for all 32 fresh requests at each batch size. Each one-request call uses one worker.

At batch eight, four workers across requests reduced paired median elapsed time by **50.8%** and **49.4%** and passed the registered 10% threshold in all seven blocks at each cutoff. OpenBLAS, OpenMP and PyTorch each reported one inner thread. The request workers start after single-thread scoring and handle independent base ranking, fusion and selection. They consumed median process CPU-to-wall ratios of **2.31** and **2.35** effective cores. Parallelizing only the final four-worker selector saved **71.9%–77.1%** on the ready FP32 or FP64 score arrays and at most **1.9%** in the complete stage. The two-worker final selector also missed the complete-stage gate.

An untimed batch-matrix diagnostic changed 549,068 and 548,712 FP32 score representations. At the second cutoff this changed one ordered dense output and one ordered hybrid output, despite maximum score motion below 9e-7. The timed worker path retains singleton arithmetic within each group. This result covers a warm exact ranking stage on one Apple M5. Offline query encoding, candidate packing and lexical-index build have separate setup timings. No relevance labels or held-out results were opened. [Immutable aggregate timings, parity and drift checks](../../../results/general_benchmarks_evidence_loss/ld-exact-full-rank-workers-debian.json.gz)

```sh
python3.11 -B scripts/replay_inputs/debian_exact_full_rank_workers/verify_public.py
python3.11 -B scripts/replay_inputs/debian_exact_full_rank_workers/replay.py \
  --fixture-only --output /tmp/kam-debian-worker-fixture.json
```

The public fixture uses generated scores only. A full replay requires authorized access to the same private bank and query directory, offline model assets and candidate cache. Pass those existing locations via `--scope`, `--assets` and `--cache`, with a fresh private output path. The wrapper verifies source and data fingerprints, retains intermediate query embeddings only in a temporary private directory, and builds the native code against the matching local macOS compiler and SDK. The exact binary was built with Apple clang 21 and SDK 26.5. An explicit `--sdk` is available.
