# Exact tiled route packing on L4

The backward pass groups selected slot positions by support. Tiled packing compacts integer positions within each 512-slot tile and visits tiles in order. It keeps a single FP32 accumulator per feature across tiles and uses the original sequence of rounded additions. The short-key arm keeps the global stable sort and casts only trusted in-range route IDs to int32. Stock and both replacements use the same forward gather.

All **16/16** cells preserve the gather and every adjoint bit. Both candidates preserve ordered device indices against an independent direct scan, match the serial ordered FP32 oracle, and pass repeated post-timing replay. The fixture covers cancellation, signed zero, subnormals and a separate empty and partial tile case. The two seeds each have balanced and concentrated routing at four shapes.

| Supports / features / slots | Tiled wall savings vs. stock | Tiled wall savings vs. stable int64 | Largest tiled p95 ratio vs. int64 | Qualified |
| --- | ---: | ---: | ---: | --- |
| 32 / 48 / 12,288 | 63.1–82.8% | 39.0–46.1% | 0.611 | Tiles and int32 sort |
| 32 / 48 / 20,480 | 72.7–82.3% | 31.0–48.7% | 0.691 | Tiles |
| 32 / 48 / 12,292 | 63.7–81.7% | 37.7–46.3% | 0.624 | Tiles and int32 sort |
| 16 / 32 / 512 | −3.3 to −1.7% | 29.4–31.0% | 0.712 | Neither |

Each range is across four seed and traffic combinations. The protocol requires at least **10%** paired median wall savings against both stock and stable int64 in each combination and a maximum **1.05** p95 ratio for five block means. Each block measures 12 eager forward and backward calls, including packing and allocation. The short-key sort misses the 20,480-slot gate at about **7.8%** against stable int64 under concentrated traffic. Peak reserved memory over the run is **22 MiB**. There is no separate per-arm peak claim.

Both of the measured full-training route sizes qualify for a separate CUDA graph trial. The 512-slot final-query case retains stock under the registered operator gate. The numbers above cover generated eager operator calls.

HPG job `53773369` stopped before CUDA evaluation when its x86-generated tensor commitments failed an exact comparison against the ARM64 fixture. All 16 cells and the structural fixture output agreed across runtimes. Retry `53780412` completed in **14 seconds** under UF DSI with an exact x86/PyTorch fixture pin, matched by all 16 GPU input commitments. It used the same code, controls and thresholds. [Technical retry wrapper](e279-retry-l4.sbatch) · [ARM64 fixture](arm64-fixture.json) · [Exact x86 fixture](x86-fixture-53780412.json)

Run `python3 -B verify_e279.py` with Python 3.10 or newer to recompute the paired ranges, p95, clocks and per-size decisions. Its output matches the [independent verification](verification.json). The [raw aggregate](aggregate-53780412.json) preserves every block clock. [Protocol](PROSPECTIVE_E279.md) · [Pinned source](source-stage.tar.gz) · [Checksums](SHA256SUMS)
