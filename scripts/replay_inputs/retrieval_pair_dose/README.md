# E420 cross-type exposure sweep

The fixed [protocol](PROTOCOL.md) establishes the matched doses, fresh codebooks, validation and scoring rules. The included `e416/` modules are the previously verified E416 generator and optimizer, bound by exact SHA-256 checks in the runner. No earlier generated data, model weights or held outcomes are included. The source bundle runs locally with Python 3.11, NumPy and PyTorch. The full reference used NumPy 2.4.6 and Torch 2.10.0 on one CPU thread. SymPy is needed only when a modular rank certificate misses its structural upper bound.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    sha256sum -c SOURCE_SHA256SUMS
    python3.11 -B run.py freeze --output new-source.safe.json
    source_pin=$(sha256sum new-source.safe.json | cut -d ' ' -f 1)
    python3.11 -B run.py fit --source new-source.safe.json --source-pin "$source_pin" --output new-fit

Add `--toy` to both commands for the separate smoke fixture. Every output must be a fresh file or directory. The fit path reauthenticates the source freeze, runs all dose/seed/gauge cells and writes its fit seal and coefficients before the held inputs are generated. The aggregate reports both gauges, validation-picked fits, runtime and exact source/gauge checks. Output hashes include actual wall clocks and may differ across runs, while the source qualification is deterministic for the tested numerical stack.

The independent `audit.py` replays the original exact local reference pins. It verifies the same query/key counts via a different traversal, the full modular matrix ranks, the direct binary64 scoring and the main paired interval in integer correctness units, without refitting. The supplied `plot.py` uses any completed aggregate to render the specified two-panel curve. No experiment has been submitted remotely.
