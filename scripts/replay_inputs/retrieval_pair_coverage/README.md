# Shared low-rank ranking under observed pair-graph coverage

The [protocol](PROTOCOL.md) specifies the first generated Learning the Geometry of Retrieval experiment. Source uses NumPy and PyTorch. Python 3.11, NumPy 2.4.6 and Torch 2.10.0 produced the local reference. NumPy LAPACK and Torch use one thread for that run. CUDA execution is available on the same source with binary64, deterministic Torch operations and TF32 disabled. CUDA execution has not been tested by this package.

Verify the exact source manifest with `sha256sum -c SOURCE_SHA256SUMS` or `shasum -a 256 -c SOURCE_SHA256SUMS`. Give each run a fresh output directory whose parent already exists.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3.11 -B run.py --device cpu --toy --out toy-replay
    python3.11 -B run.py --device cpu --out cpu-reference-replay

To replay the reference design on one authorized CUDA device, use the locally installed compatible PyTorch and NumPy. Pin one visible device according to the local scheduler or environment.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python3.11 -B run.py --device cuda --out cuda-replay

Each output has `fit-release.json` and `frozen-fit-only-states.npz` written and sealed before test carrier creation. It has `aggregate.safe.json` after all registered source, optimizer, oracle and score checks. Runtimes and resulting file hashes can differ across machines. In particular, tight blocked baseline tie counts can change due numerical roundoff. The layout, exposure and integer certificate should match exactly. The CPU toy is deliberately separate from the five-seed registered result.

The independent reporting audit verifies file pins, all raw coefficient replay, and direct binary64 teacher scores before summarizing unsupported-coordinate residuals. It never refits or changes the original score threshold.

    sha=$(sha256sum cpu-reference-replay/aggregate.safe.json | cut -d ' ' -f 1)
    python3.11 -B audit.py cpu-reference-replay "$sha" > independent-audit.safe.json
