# Validate exact, shape-only expert backward dispatch on two GPUs

Freeze the four shapes that saved more than 20% under both route-concentration patterns in the original L4 sweep. For a trusted exact top-four caller, the static policy selects the fixed-order adjoint only for contiguous FP32 values with 32 supports, 20,480 selected slots and feature width 33, 48, 64 or 128. Every other shape or an untrusted caller keeps stock advanced indexing. The policy uses tensor metadata and retains the stock forward gather.

L4 and RTX PRO 6000 each verify **66/66** generated forward-and-adjoint cells against stock and an independent ordered FP32 oracle. All **24** eligible cells independently retain more than 20% isolated median savings, and all **42** fallback cells stay within the 5% limit. The worst measured fallback slowdown is **0.71%** on L4 and **0.53%** on RTX. Stock and policy both replay exactly in CUDA graphs using changed values, indices and cotangents at all 11 shapes.

| GPU | Eligible share of the 96-call tape | Stock p50 calls/s | Policy p50 calls/s | Paired throughput gain | Policy/stock p95 time |
| --- | ---: | ---: | ---: | ---: | ---: |
| L4 | 50% | 859 | 1,481 | +71.9% | 0.595 |
| L4 | 25% | 945 | 1,241 | +31.3% | 0.761 |
| RTX PRO 6000 | 50% | 851 | 1,404 | +62.7% | 0.627 |
| RTX PRO 6000 | 25% | 904 | 1,195 | +32.4% | 0.761 |

The timing includes actual dispatch, forward gather and backward, with device-resident generated inputs. Isolated and captured clocks do not enter these mixed measurements. The tape sets the eligible share. Measuring that share and the remaining optimizer bottlenecks in complete training is a separate step.

**HPG receipts.** UF DSI L4 `53772061` and Joel Harley RTX `53772062` each complete in 28 seconds with exit `0:0`. The independent verifier replays both exactness decisions, the 66-cell census and both mixed timing guards using separate device aggregates.

Extract [the pinned source stage](source-stage.tar.gz) into a new directory. From the extracted stage with NumPy and PyTorch installed, run

```sh
PYTHONPATH=.:scripts python3 -B verify_e274.py \
  --terminal "$RECORD/run-l4-53772061/terminal.json" 6448ef18d1459d4f088b1b24584d61376af86d891a77a39b5983af328bd39720 \
  --terminal "$RECORD/run-rtx-53772062/terminal.json" f95c0bfa73d08fc7f24e3a227ec9986160fda0e52af65aa0e1994fd368b4da8e \
  --output "$NEW_VERIFICATION"
```

Set `RECORD` to the absolute path of this directory and `NEW_VERIFICATION` to a fresh output path. The expected result is [combined.json](combined.json).

[Protocol](PROSPECTIVE_E274.md) · [Dispatch source](shape_dispatch_e274.py) · [Generated CPU fixture](generated-e274-fixture.json) · [Checksums](SHA256SUMS)
