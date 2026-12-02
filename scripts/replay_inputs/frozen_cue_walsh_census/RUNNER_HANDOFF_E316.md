# E316 isolated source-only runner

The frozen study is defined in PROSPECTIVE_E316.md and LOCK_E316.json. The full input census produces all 104,976 lexically ordered bare observations, with 144 fixed-layout tail duplicates committed and excluded, and matches independent byte pins. Identical fixed [288,9] batches run through 20 authenticated final networks and 10 exact per-family initial networks. Ten additional adaptive-twin initial snapshots are verified on CPU for provenance and never add rows to a model panel. The inherited stage and E308 safe receipts independently authenticate native E290 final files, runtime, tensors, and prior endpoint replay. No original response rows, episodes, held inputs, model training, or readout fitting enter this implementation.

FP32 GPU extraction keeps only temporary per-model buffers and emits pre32, raw4 and post4 from the same hooked call. First and last post4 features must match the native extractor bitwise. An exact first capture replay, fixed batch permutation and duplicate tail check guard the carrier. For timing, forward synchronization, canary synchronization, transfer including CPU widening, and CPU moments are separately recorded as descriptive. The FP64 reduction explicitly subtracts one sign world's feature for nonconstant Walsh modes before mean restoration. This keeps mathematically cue-constant controls exact in finite arithmetic. Closed-form and direct checks protect covariance and all six flip identities. The linear pre-to-raw bridge must match every mask under a separate bound.

## Generated local verification

Use a Python environment with NumPy and CPU PyTorch. Checks below make no network or HPG calls. The numeric fixture records current local library version strings, so an exact receipt comparison applies to the recorded NumPy 2.4.6 / CPU PyTorch 2.10.0 host. Actual L4 execution must separately match the older inherited production runtime.

```sh
shasum -a 256 -c E316_STAGE.sha256
python -B fixture_e316.py | cmp - generated-cpu-safe.json
PYTHONPATH=parent_e308/engine OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B fixture_runner_e316.py
bash -n e316_l4.sbatch
```

## Physical admission

On the existing authorized non-Bala UF DSI storage, set STAGE to the extracted source-only directory. Set E290_FIT to the exact approved directory containing the sealed 20 cell-* terminals. OUT must be a fresh child of an existing output directory. Review before submission. The single L4 request uses the original PyTorch 2.8.0+cu128 precision policy, physical maximum 8 minutes, application ceiling 300 s and 4 GiB PyTorch peak reserve.

```sh
sbatch "$STAGE/e316_l4.sbatch" "$STAGE" "$MANIFEST_SHA256" "$E290_FIT" "$OUT"
```

The only expected run artifacts are checkpoint-roster.json and aggregate.json, or stop.json on a logical failure. Keep scheduler accounting with SHA-256 receipts for the aggregate outputs. They contain no activations, weights, response values, bare row arrays or per-row hidden features. A source, resource or parity stop preserves all original scopes and should be examined before choosing a new run. Do not release a partial contrast.
