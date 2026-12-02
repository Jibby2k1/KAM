# Exact training with a varying final-bank loss mask

The GPU receives the actual selected rows each update and builds a fixed-capacity descriptor in the captured graph. The compact final-bank backward keeps original encounter order. The earlier bank stays on the full path because its output can mix across token rows. Both widths and both seeds match the inspected forward, route, gradient and optimizer bits for the dense, terminal-bridge and two sparse cohorts.

| Nominal selected rows | Width 48 wall-time reduction | Width 80 wall-time reduction |
| --- | ---: | ---: |
| 12.5% | 2.716–3.746% | 0.584–2.035% |
| 25% | 1.763–2.490% | 0.036–0.145% |

The table measures the full optimizer including descriptor construction, staging and lookup, versus the stable full-bank path for the same objective and tape. Zero of eight sparse cells meet the registered 10% decision. The dense fallback is exact, with a worst paired wall ratio of 1.00343. Preparing descriptors outside the timed operation yields 2.321–5.973% across the sparse cells and is a diagnostic. The original terminal-only bridge gives 8.462–9.479% with the generic device descriptor and 10.353–11.943% with the specialized index. Keep the optimization decision scoped to this generated tape and implementation. [Exact dependency proof](../expert_terminal_dependency_lean/README.md)

UF DSI canary `53792925` completed in 20 seconds. Physical timed slots `53793404_0` and `53793404_1` completed in 78 seconds each. Maximum total task allocator reservation was 1,142 MiB with the diagnostic lanes resident. The [independent aggregate](verified-e312.json) records the full paired clocks, resource scopes and gate decision. [Frozen protocol](PROSPECTIVE_E312.md)

Extract [source-stage.tar.gz](source-stage.tar.gz) into a fresh directory and follow the [local replay](STAGE_HANDOFF_E312.md#cpu-verification). The untouched CUDA terminals in this directory also suffice for the collector documented under [physical canary and timing](STAGE_HANDOFF_E312.md#physical-canary-and-timing). A fresh-source collection reproduced the archived aggregate byte for byte at SHA-256 `2bc21d1f4690e03b80c8b61feb590609ce3cea4dba3143fb94d6c01db8527fdd`. The stage manifest digest is `f88fde722e9a8096a73cfb5d6435572eb6d9066e86aeccbc116deb139f0c061a`.
