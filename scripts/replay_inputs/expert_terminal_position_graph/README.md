# Restrict the final bank backward to known supervised positions

The generated B64 decoder supervises only each sequence’s final token. After its final bank, RMSNorm and the vocabulary projection operate on tokens independently. A separate stock graph verifies that every omitted gradient magnitude is zero and that earlier layers have nonzero contributions outside those positions. Each final-bank candidate retains exactly 256 routes and all original forward values. The physical implementation copies the retained rows before the original stable sort and fold. The indexed implementation reads the known addresses directly and preserves ordered FP32 addition.

The admitted CUDA controls cover both widths, stock fallback on an unsupported objective, invalid shape or striding, and a deliberately earlier-position loss that makes removal wrong. The full optimizer preserves exact audited logits and loss, both routes and weights, all gradients and model state and every AdamW step and moment. There are **31** observation points in each seed-width cell, three warmups, 16 individually checked graph updates and 768 timed graph updates per arm. The clocks include input copies and the full update.

| Width | Stable int64 p50 | Zero sentinel p50 | Physical p50 | Indexed p50 | Widened dot p50 | Indexed savings vs. stable | Indexed savings vs. sentinel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 1.892–1.967 | 1.773–1.838 | 1.721–1.788 | 1.698–1.763 | 1.311–1.311 | 10.27–10.38% | 4.11–4.27% |
| 80 | 2.668–2.672 | 2.476–2.561 | 2.418–2.517 | 2.416–2.504 | 1.898–1.904 | 6.29–9.43% | 2.25–2.43% |

Intervals show the two seed p50s in wall milliseconds. The registered speed threshold compares individual p50 ratios. Indexed passes the 10% fixed comparator at width 48 and misses the 5% sentinel comparator at both widths. Physical misses both full gates. The indexed path remains **26.9–34.5%** slower than widened dot in median wall time and keeps its p95 under the sentinel p95 in all four cells. At widths 48 and 80, the two indexed capture increments are **33.20 / 59.17 MiB** for each width and seed, equal to stable and sentinel capture increments under this measured setup. Whole-width reserved memory across all eight graphs peaks at **930 MiB**. This memory number concerns the simultaneous test, rather than a production arm in isolation.

UF DSI L4 canary `53785120` completes in **14 s**. The two timing slots `53785794` complete in **45 and 44 s**. The [combined verifier](verified-e298.json) checks omitted-gradient geometry, timing and all speed decisions. [Frozen experiment](PROSPECTIVE_E298.md) · [Pinned source stage](source-stage.tar.gz) · [Replay commands](STAGE_HANDOFF_E298.md) · [Checksums](SHA256SUMS)
