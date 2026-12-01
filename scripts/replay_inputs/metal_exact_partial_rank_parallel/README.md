# Exact batched rank against persistent CPU workers

This fresh comparison fixes the batch size at eight queries and keeps the original exact score and tie rules. The CPU arms test native serial, two-worker and four-worker execution in one process. Native workers persist across measured calls and use separate scratch buffers. The timed operation includes dispatch and completion wait. Device-ready Metal includes synchronized selection, winner transfer and the host row-ID lookup. Host-ready Metal adds per-call float32 score upload. [Single-thread comparison](../metal_exact_partial_rank/) · [Frozen worker-control protocol](protocol.json)

| Candidates | CPU published, 1 thread | CPU native, 1 thread | CPU native, 2 workers | CPU native, 4 workers | Metal device-ready | Metal host-ready |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 37,197 | 1.1249 ms | 1.1216 ms | 0.6071 ms | 0.3281 ms | 0.7531 ms | 1.3040 ms |
| 100,000 | 2.6052 ms | 2.7118 ms | 1.4578 ms | 0.8547 ms | 1.3735 ms | 2.6043 ms |
| 524,288 | 16.8595 ms | 16.7528 ms | 8.9123 ms | 4.7870 ms | 4.0547 ms | 5.9799 ms |

Four workers reduced the paired median elapsed time by **70.8%** at 37,197 candidates and **68.5%** at 100,000 compared with native serial. They met the prespecified 25% reduction at both supported widths. Against the four-worker CPU, device-ready Metal took **2.325×** and **1.590×** as long at those widths. Host-ready Metal took **3.981×** and **3.047×**.

At 524,288 candidates, the exploratory device-ready ratio was **0.857×** against four workers. Only three of seven blocks cleared the 15% threshold. Host-ready Metal took **1.249×** as long. Neither Metal route passed its gate against the complete CPU comparison at any shape. The scoped single-thread crossover does not establish a benefit over CPU query parallelism.

All six arms returned the same stable top-128 order on 96 fresh generated query rows. Two-worker and four-worker repeats also matched at the exact scheduling checks. These are warm batch timings on one Apple M5. Score production and ranking quality have separate scope. [Full paired worker comparison](../../../results/general_benchmarks_evidence_loss/ld-generated-metal-exact-top128-parallel.json.gz)

```sh
python3.11 -B scripts/replay_inputs/metal_exact_partial_rank/verify_public.py
python3.11 -B scripts/replay_inputs/metal_exact_partial_rank/replay.py --parallel --output /tmp/kam-top128-workers.json
```
