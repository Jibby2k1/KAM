# E544 · Exact saved-state region diagnostic

Use Python 3.11 and NumPy 2.4.6. The inputs are the exact already published E534 source and safe generated receipt and the exact E537 proof source stage. The source uses no private data or held evaluator. No original artifact is overwritten.

```sh
shasum -a 256 -c E544_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B fixture_e544.py | cmp - FIXTURE_E544.safe.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B diagnose_e544.py \
  --e534 /absolute/paired_connectivity_equal_displacement_e534 \
  --e537 /absolute/log_positive_rank_one_lean_e537 \
  --output /fresh/path/generated-half-product.safe.json
```

The historical commitments and exact aggregate classifications should match under the same numerical environment. Elapsed time will differ. The fixtures verify the included exact half boundary, a one-ULP smaller observed product, coherent component flips and exact zero ties, independent rational loss and first-saved transition semantics. [Results](RESULT_E544.md)
