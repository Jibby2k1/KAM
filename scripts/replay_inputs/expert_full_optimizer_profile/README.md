# Profile the complete matched optimizer update

Run both 48- and 80-token conditions on two fresh generated seeds on L4. Compare stock K1, fixed-order K1 and widened dot with matched minibatches and optimizer updates. A separately initialized stock repeat verifies exact state. At all 28 audited points per seed and width, the three K1 trajectories reproduce the registered route, logit, gradient, parameter and optimizer bits. Resource clocks include graph-input staging.

| Width | Stock to fixed K1 wall savings | Fixed K1 / widened dot wall | Fixed K1 minus widened dot wall |
| --- | ---: | ---: | ---: |
| 48 | 35.16% | 1.488× | +0.642 ms/update |
| 80 | 41.66% | 1.431× | +0.818 ms/update |

Those clocks come from 384 unprofiled timed updates per lane, seed and width. Separate matched Kineto runs capture 24 updates per lane. The 2 fixed fold calls per update, original indexed backward calls and named Adam event are observed across both seeds and widths.

| Extra traced device activity, fixed K1 minus widened dot | Width 48 | Width 80 |
| --- | ---: | ---: |
| Fixed-order expert fold | +266.0 µs | +459.4 µs |
| Sort/search by kernel-name rule | +137.5 µs | +143.0 µs |
| Top-k by kernel-name rule | +29.1 µs | +39.6 µs |
| GEMM by kernel-name rule | −2.4 µs | −15.8 µs |

The original K1 indexed backward contributed 1,364 µs at width 48 and 2,359 µs at width 80, in matched name-level device time. The fixed fold replaces that event and remains the largest measured extra category relative to widened dot. The names can include operations shared across modules. The trace reports sums, unions, overlap and per-event names separately. These durations are device activity during profiled execution. The unprofiled clocks measure complete observed update time.

**HPG.** The first array `53776784` completes both exact trajectories but withholds automatic attribution when the host marker count mistakenly includes a mirrored marker. The separate retry `53778081` counts host marker categories explicitly, retains the original GPU marker/workload rules and clears the profile gate for all four seed-width combinations. The retry tasks take 27 and 30 seconds.

Extract the [source stage](source-stage.tar.gz) and [safe per-device aggregate receipts](device-aggregate-receipts.tar.gz) separately. Use `collect_e284.py` from the extracted source stage with the exact E265 parent. Provide slot 0 terminal `run-53778941-0/terminal.json` pinned at `3903b1acb2902903b028e9ad939f4ee17e158e7ca61ca954323da74ef063fd47` and slot 1 terminal `run-53778081-1/terminal.json` at `8a0734d7b8459090eded66806ce03ffd44641c0dde68e88f88ad620b46a806ce`. The expected combined receipt is [aggregate.json](aggregate.json) with SHA-256 `d3b04385a7dbf8706db004b2247f1ff239ce81e0810740252a8b3cf1d7ffa75e`.

[Protocol](PROTOCOL.md) · [Parser-only retry](TECHNICAL_RETRY_E284.md) · [Earlier 1,024-update comparator](../expert_fixed_order_long/README.md)
