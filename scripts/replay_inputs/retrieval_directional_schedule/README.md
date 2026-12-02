# E423 directional leverage and held sign transfer

This is a new exploratory scope, with exact unlabeled schedule selection and a separately sealed shifted feature presentation. See the [fixed protocol](PROTOCOL.md). The runner authenticates the inherited E416 rank-three optimizer and E422 schedule layout. Python 3.11 with NumPy, PyTorch and SymPy reproduces the computation locally. The reference used NumPy 2.4.6, Torch 2.10.0 and SymPy 1.14.0.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    sha256sum -c SOURCE_SHA256SUMS
    python3.11 -B run.py toy-source-stop --output toy-source-stop.safe.json
    python3.11 -B run.py freeze --output source-new.safe.json --timing timing-new.safe.json
    pin=$(sha256sum source-new.safe.json | cut -d ' ' -f 1)
    python3.11 -B run.py fit --source source-new.safe.json --source-pin "$pin" --output fit-new

The separately registered random toy seed stops at a duplicated key vector. The positive hand-built equal-trace counterexample and negative toy receipt are stand-alone checks. The full fit uses five independent registered seeds. The pre-label source phase uses exact integer determinants and checked integer inverse identities. The first phase draws feature codebooks and evaluates comparison geometry. Teacher signs are introduced after the seal. The fitting phase rebuilds the exact plan before drawing teachers, fits the fixed cells, and seals their coefficient file before creating evaluation data. Solver and application clocks are descriptive.

The independent audit loads the reference source and fitted outputs, verifies the exact leverages again with a characteristic-polynomial inverse and recomputes the main signed scores and paired interval without fitting. The full source-only archive excludes all model states and outcome files. No HPG, Git or data acquisition is involved.
