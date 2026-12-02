# E524 · Generated paired geometry experiment

Run with Python 3.11 and NumPy. The study uses exactly two degree-matched graph geometries, two paired hidden gauges and 12 source/initialization seeds. There are no model files or external dependencies beyond NumPy. The generated aggregate was produced using NumPy 2.4.6.

```sh
shasum -a 256 -c E524_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B fixture_e524.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B paired_e524.py --output /fresh/path/generated-result.safe.json
```

The 4×4 exact fixture independently enumerates all 256 signed factor assignments per observed design, checks the matrix-rank and orientation-marginal controls, reconstructs folded gradients explicitly, solves the convex ridge comparator directly and checks the zero-factor gradient. The full fit releases seed-level metrics and hash commitments after every predetermined trajectory snapshot seals. Clock values may differ across runs. The result summary keeps deterministic identifiability separate from Adam's finite numerical outcome. The analytic optimum audit is supplemental and changes no registered procedure.

- [Prospective design](PROSPECTIVE_E524.md)
- [Generated findings](RESULT_E524.md)
- [Exact objective optimum](OPTIMUM_E524.md)
