# Exact center × direction score interventions

This diagnostic reconstructs four full score pairs on the original inventory for each held question pair. Mixed fields use both questions after scoring. Native queries and labels remain owner-local. [Frozen interpretation and score axes](PROSPECTIVE_E491.md)

The generated fixture uses NumPy and Python 3.11 or later. It compares arbitrary binary64 mixtures to a separate rational construction, checks exact stable ties, and tests a strict checkerboard and a strict ranking with incomplete support. Use one host BLAS thread for the replay.

```sh
shasum -a 256 -c E491_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B fixture_e491.py | cmp - GENERATED_E491.safe.json
```

The owner diagnostic requires the same pinned rank, selection, bridge, materialization, token, and owner paths as the fixed E487 grade. Supply the exact separate E487 source directory with `--e487-source`, the aggregate with `--e487-grade`, and its digest with `--e487-grade-sha256`. Supply the E491 `--stage-sha256` and a fresh aggregate path with `--output`. Use `python3 -B owner_e491.py --help` for the complete argument list. Archived ordinary and intervention rank lists and the E487 whole paper metrics are checked again before saving the aggregate.
