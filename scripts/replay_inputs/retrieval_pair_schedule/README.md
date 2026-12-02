# E422 label-blind full-rank schedule selection

The preregistered generated [protocol](PROTOCOL.md) uses fresh codebooks and 60 independently scored model cells. The included E416 design and Adam readout are authenticated by exact SHA-256 pins. The label-free source stage uses only observed query/key vectors. After the schedule is sealed, the fit stage independently rebuilds those codebooks, introduces teachers, and seals fit state and selection before creating held labels. The entire fit and score path runs on one CPU thread.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    sha256sum -c SOURCE_SHA256SUMS
    python3.11 -B run.py freeze --output reproduced-source.safe.json --timings reproduced-selection-times.safe.json
    pin=$(sha256sum reproduced-source.safe.json | cut -d ' ' -f 1)
    python3.11 -B run.py fit --source reproduced-source.safe.json --source-pin "$pin" --output reproduced-fit

Use `--toy` in both phases for the separate small software check. The submitted source bundle includes no scored inputs or selected coefficient arrays. Local reference used Python 3.11, NumPy 2.4.6 and Torch 2.10.0. Deliberately separate timing files contain wall clocks. The independent `audit.py` binds prior local output hashes, checks the search maximum from SVD, re-enumerates integer graph ranks and marginals, and recomputes the matched interval in integer correctness units. No HPG command or third-party data source is involved.
