# E248 fixed physical cardinality stage

The package stages the frozen E236 JSON-v2 reader helpers and public upstream aggregate, the E248 lock and code, a generated CPU fixture, the one-GPU array entry point, and an independent aggregate verifier. It uses the original E209 held token wire and frozen reader reference from cluster custody. Stage locally first, then use a fresh cluster stage and output parent for E248. No other allocation or work directory is involved.

    sbatch --array=0-2%1 "$STAGE/e248_serving.sbatch" "$STAGE" "$E209_REMOTE" "$PINNED_E191_MODEL_ROOT" \
      "$E248_OUTPUT_PARENT" "$E248_MANIFEST_SHA256"

The shell verifies the E248, inherited E236 and nested E209/E191 manifests. Array indices 0, 1 and 2 run untouched, KAM seed 731201, and dot seed 731201. The task limit is 10 minutes on a single Joel RTX PRO 6000. Its argument paths and release pins are the existing E236 JSON-v2 paths and controls. The new output parent must exist. Create it and the extracted stage with mode 0700. Preserve output directories and terminal receipts on nonzero dispositions.

A per-arm worker first seals generated admission. It then replays every historical view, replays the deterministically changed fixed-shape peer groups, verifies both serving schedules and times complete synchronized sweeps. A missing or mismatched exactness gate withholds timing promotion. Only aggregate run files should be retrieved through ordinary result collection. The verifier accepts exactly three terminal paths and their SHA-256 pins. Paths should point to result directories containing their associated aggregate and generated admission files.

    python -B verify_e248.py --terminal "$T0" "$S0" --terminal "$T1" "$S1" \
      --terminal "$T2" "$S2" --output "$COMBINED"

The matched 384-request replay uses 51 logical units, 51 one-view launches with 16 filler rows, and 97 mirrored launches. The throughput decision is scoped to ready pretokenized saturated sweeps on the pinned stack. All scopes and the meaning of separate semantic qualification are fixed in [the prospective protocol](PROSPECTIVE_E248.md).

The standalone generated CPU check requires Python 3.11 or newer, NumPy and Torch. It uses generated tokens at the public shape census, and tests all pass and failure branches without accessing any blind source wire, GPU results, or earlier per-view scores.

    python -B fixture_e248.py --output /path/to/fresh-generated-recheck.json
    cmp generated-e248-fixture.json /path/to/fresh-generated-recheck.json
