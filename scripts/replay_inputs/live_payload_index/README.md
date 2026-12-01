# Exact event-driven archival membership on two CPUs

After publishing a whole batch, check each newly visible original row plus its immediate visible successor. Compute the current prefix-change flag for these candidates and record the first release at which a row is necessary. Both index implementations reproduced the full first-witness vector on every timed workload. [Formal atomic update](../live_release_update_lean/README.md) · [Generated protocol](PROTOCOL.md) · [Full timings](aggregate-v1.json)

| Records and releases | ARM64 scan | ARM64 Fenwick | AMD EPYC scan | AMD EPYC Fenwick |
| --- | ---: | ---: | ---: | ---: |
| 4,096 and 32 | 0.232 ms | 0.331 ms | 0.399 ms | 0.552 ms |
| 4,096 and 128 | 0.637 ms | 0.290 ms | 0.926 ms | 0.546 ms |
| 65,536 and 32 | 4.334 ms | 3.666 ms | 7.536 ms | 12.009 ms |
| 65,536 and 1,024 | 53.860 ms | 3.589 ms | 225.124 ms | 11.934 ms |
| 65,536 and 4,096 | 180.253 ms | 3.589 ms | 900.500 ms | 11.956 ms |
| 262,144 and 512 | 264.750 ms | 17.911 ms | 473.962 ms | 58.954 ms |

At 65,536 records and at least 1,024 releases, Fenwick reduces median time by **93.3–98.0%** on ARM64 and **94.7–98.7%** on AMD EPYC. At 4,096 records and 32 releases, the scan is faster on both processors. The ordered-tree route can accept exact semantic positions without allocating a rank/select slot for every position and also passes the high-release timing threshold. An implementation that uses either method still needs a durable source for previously omitted records that later become necessary. [Late-revision example](../ons_live_retention/README.md)

Both measured calls include allocation, atomic batch insertion, status computation and returning a full first-witness vector. They start from exactly the same generated prebucketed records and verify results after every timed call. Nine measured repeats balance each route across positions. All three algorithms pass the **1,555** generated cases with an independent backward scan. A separate code review repeated **1,503** small histories and **52,272** rank/select checks. The benchmarked backward scanner uses nonnegative payloads, and the event index assumes unique original positions and append-only visibility. No archive file I/O, language model, or end-user query latency is part of this timing.

The independent AMD EPYC 75F3 run uses a single core on UF DSI job **53735976**, which completed in **23 seconds**. [Job receipt](receipts/accounting.txt) · [ARM build](receipts/arm-build.txt) · [EPYC build](receipts/compiler.txt)

Run `python3 -B verify_public.py` to recalculate all reported timed medians from the frozen timing inputs.
