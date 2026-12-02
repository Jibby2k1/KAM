# E212 collection-only amendment

Job 53748239 stopped because the CPU annotation-name lookup did not observe exactly one event per range on the deployed profiler. No device-kernel result reached the terminal receipt. Preserve the hardware, weights, input, shape matrix, flag order, raw BF16 comparison, repeat count and original scope.

Collect each warmed projection call in its own isolated one-operation profiler window after synchronizing the device. Read the CUDA device activity names directly and record per-window launch counts, with correlated CPU mm child information as a diagnostic. No many-range name join is required. Require each window to have an actual CUDA activity and a matching repeated exact name count. This is an instrumentation change made before any accepted kernel symbol result. Profiling time has no performance interpretation.
