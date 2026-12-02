# E432 · Cached factor ranking

[The frozen prospect](PROSPECTIVE_E432.md) specifies the stock E424/E430 residual head, measured phases and exactness requirements. This source bundle uses generated arrays. It makes no network request and requires no model file.

Verify the immutable archive and run the portable fixture with Python 3.11, NumPy and PyTorch.

```bash
./install_check.sh python3
```

The archived fixture used CPU PyTorch 2.10.0 and NumPy 2.4.6. Its tiny dyadic reference computes score and tie order with standard-library fractions. On another runtime, the timing harness checks case identity and measures parity independently. Current-device floating point differences remain outcomes.

## Benchmark commissioning

The stage pin is the SHA-256 of `E432_STAGE.sha256`. Use a fresh output file. For physical CUDA commissioning, provision one allowed visible device and use the existing authenticated PyTorch CUDA runtime. No source edit or merged install is needed.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B benchmark_e432.py \
  --stage-sha256 "$E432_STAGE_PIN" --device cuda --case all \
  --output /absolute/owner/e432-generated-cuda.safe.json
```

Use `--device cpu` for matched CPU replay. Each case records one cold scope per route, six paired four-pass ABBA or BAAB warm brackets, independent bitwise score and exact ordered rank checks, and allocated/peak CUDA memory where applicable. CPU rows provide logical cache bytes and no process-memory estimate. The warm path includes actual host rank selection and device transfers. A CUDA-event interval here encloses the application scheduling gaps as well as accelerator work.

## Separate owner-native use

Accept the explicitly authorized, hashed eight-array numeric ABI computed from the locked role and checkpoint. Store arrays in a mode-0600 NPZ in the owner archive. The exact field geometry is:

| Field | Dtype | Shape |
|---|---|---|
| query_vectors | float32 | unique queries × 384 |
| key_vectors | float32 | unique keys × 384 |
| qref | int32 | queries |
| kref | int32 | real candidate occurrences |
| kinds | uint8 | real candidate occurrences |
| offsets | int64 | queries + 1 |
| u, v | float32 | 384 × 16 each |

Float arrays must be C-contiguous. Reference rosters must cover their frozen tables with indices starting at zero, query boundaries use prefix offsets, and kinds are valid binary source-type flags. The ABI deliberately excludes labels, raw text, model checkpoint containers, answer metadata and unit identifiers.

An owner should seal the original role/feature/checkpoint provenance outside this script. Then authenticate the original NPZ and use the seal-only command to commit its canonical numeric case independently before timing.

```bash
python3 -B benchmark_e432.py --stage-sha256 "$E432_STAGE_PIN" \
  --owner-input /absolute/owner/fixed-case.npz --input-sha256 "$OWNER_NPZ_PIN" \
  --seal-only --output /absolute/owner/e432-fixed-native-case.safe.json
```

For the matched native benchmark, pass the same container and stage pins, omit `--seal-only`, and add `--canonical-case-sha256 "$OWNER_CANONICAL_PIN"` from the authenticated safe seal and `--device cuda`. Do run different data/checkpoint cases separately. Authenticated results contain aggregate case geometry, parity, clocks and allocation quantities only.

The measured paired median saving determines whether amortization estimates exist. Cache build overhead divided by that observed saving gives the minimum strictly favorable number of warm reuses. The separately reported cold-total difference gives minimum future passes after the first full result. Keep exact score-bit, full stable-rank and ordered-top-three decisions distinct. Any native or hardware claim is scoped to the recorded paired case, runtime and device.
