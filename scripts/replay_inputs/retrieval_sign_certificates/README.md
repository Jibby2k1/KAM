# E418 exact ranking-sign certificates

Start with the exact local E416 [source and reference layout](../retrieval_pair_coverage/README.md). The E416 root supplied to this replay must contain the pinned `design.py`, `cpu-full-v1/` release and model state files and, for the separate smoke, `toy-v1/`. No new fit or remote resource is needed.

Python 3.11 with NumPy supports freezing and independent certificate re-verification. The bounded LP proposal path uses SciPy 1.17.1 and SymPy 1.14.0. Exact certification uses Python integer arithmetic, including clean alternate-gauge checks. The solver-free verifier does not import SciPy or SymPy. Set one thread on the available BLAS runtime for the descriptive frozen readout parity check.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3.11 -B run.py fixture --output fixture-replay.safe.json
    python3.11 -B run.py freeze --parent "$E416_ROOT" --output sample-replay.safe.json
    sample_pin=$(sha256sum sample-replay.safe.json | cut -d ' ' -f 1)
    python3.11 -B run.py solve --parent "$E416_ROOT" --sample sample-replay.safe.json \
      --sample-pin "$sample_pin" --output probe-replay
    cert_pin=$(sha256sum probe-replay/certificates.json | cut -d ' ' -f 1)
    python3.11 -B run.py replay --parent "$E416_ROOT" --sample sample-replay.safe.json \
      --sample-pin "$sample_pin" --evidence probe-replay/certificates.json \
      --evidence-pin "$cert_pin" --output independent-replay.safe.json

Add `--toy` to freeze, solve and replay for the separate E416 toy. The freeze phase is independent of solver availability. Exact evidence classification can be rechecked on any platform capable of representing the signed integer design; the descriptive fit-score replay also authenticates the prior binary64 readout and uses the locally verified NumPy arithmetic. New output directories and file targets are required. `certificates.json` contains solver proposal statuses and only generated exact certificate representations. `FROZEN_SAMPLE.safe.json` binds the exact source and picked row indices. These source fixtures are generated controls.

To verify exact forcing and reversal without loading the old model weights or running any solver, use the generated parent design plus its aggregate and fit-release receipts. The same certificate pin and metadata still apply.

    python3.11 -B verify_exact_only.py --parent "$E416_ROOT" \
      --sample sample-replay.safe.json --sample-pin "$sample_pin" \
      --evidence probe-replay/certificates.json --evidence-pin "$cert_pin" \
      --output exact-only-replay.safe.json
