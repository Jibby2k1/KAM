# E472 · Blinded execution wrapper for E467

This wrapper freezes four successive operations with independent safe receipts. The source package contains no data. The original E451 training selection is pinned at `23bb72323f23dd84bd5e3e30db035e5e709502185be71c58a2e98393a0dd81a6`. The exact E451 source package and E437 token helper are external pinned source parents. The E467 center core is vendored byte-for-byte. Use Python 3.11 with NumPy and Torch. The provisioning command also needs the existing pinned tokenizer dependency and tokenizer JSON, without loading an encoder.

## Safe input and numeric contracts

All paths in the path-only JSON configurations and CLI flags are absolute owner paths. Each phase writes a separate, fresh owner-only output directory. It prints only its safe receipt checksum. NPZ names and array types stay immutable. Existing fit/tuning and E466 inputs are reused without changes.

| Phase | Exact JSON configuration keys | Output |
|---|---|---|
| `provision` | `fit`, `tuning`, with each object containing `blind` and `tokens` | `provision.safe.json`, `{fit,tuning}-inventory.private.npz` |
| `fit` | `fit`, `tuning`, with each object containing `tokens` and `features` | `fit.safe.json`, `center.private.npz` |
| `calibrate` | `tuning` with `tokens` and `features`, and separate `tuning_labels` directory | `calibration.safe.json` only |
| `rank` | `tokens`, `features`, `source`, `stock` | `rank.safe.json`, `ranking.private.npz` |

The `blind` values are the original E450 `reader.private.json` paths for fit and tuning. A `tokens` directory has the authenticated token receipt and NPZ. A `features` directory similarly contains the encoder receipt and NPZ. `source` is the safe E466 materialization receipt file. `stock` is the complete original E470 rank directory. The `tuning_labels` directory is the original E450 TRAIN-derived `support-roles/tuning` owner directory. No label directory is accepted by any other phase. The numerical provisioning output has only uint8 inventory HMAC bytes, int32 normalized candidate equivalence classes, and int64 candidate offsets. The fit equivalence array is empty. No text leaves the provisioning process.

The rank stage accepts the independent E470 all-18-arm receipt and arrays and authenticates all stock rank arithmetic. It reads only the passage member of the verified E466 feature NPZ for correction. The E451 selection is validated against the same checkpoint roster hash used by E470. Output arrays are `scores` float64, `ranked_ordinals` int32, and `candidate_indptr` int64. The E472 major axis consists of stock, global, conditional and donor, each in original true seed order `451013/451031/451043/451057/451069`. All five stock rows are bitwise identical to original indices 3–7. There are 1,544 query rows over 58,904 complete occurrences. No held pairing or label is exposed to these operations. All E470 baseline rows remain in the separate original archive.

## Replay and owner commands

`E451_SOURCE` is the exact E451 source directory containing its pinned manifest and inherited stage. `E437_SOURCE` is a directory containing the exact frozen `handoff_e437.py` and `e435_source.py`. The device for calibration and rank must be the original E451 checkpoint selection device type and the E470 stock device type. A CUDA mode accepts one visible GPU. Fit only uses FP64 NumPy. Use one BLAS thread for replayable numerical fits unless an additional separately scoped implementation comparison is intended.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B fixture_e472.py --e451-source "$E451_SOURCE"
STAGE_SHA=$(shasum -a 256 E472_STAGE.sha256 | cut -d ' ' -f 1)
common=(--stage-sha256 "$STAGE_SHA" --e451-source "$E451_SOURCE"
        --e450-handoff "$E450_HANDOFF" --e451-selection "$E451_SELECTION_DIR")
python3.11 -B wrapper_e472.py provision "${common[@]}" \
  --config "$PROVISION_CFG" --e437-source "$E437_SOURCE" --tokenizer "$TOKENIZER" \
  --owner-nonce "$OWNER_NONCE" --output "$PROVISION_OUT"
python3.11 -B wrapper_e472.py fit "${common[@]}" --config "$FIT_CFG" \
  --provision "$PROVISION_OUT" --provision-sha256 "$PROVISION_SHA" --output "$FIT_OUT"
python3.11 -B wrapper_e472.py calibrate "${common[@]}" --config "$CALIBRATION_CFG" \
  --provision "$PROVISION_OUT" --provision-sha256 "$PROVISION_SHA" \
  --fit "$FIT_OUT" --fit-sha256 "$FIT_SHA" --device cuda --output "$CALIBRATION_OUT"
python3.11 -B wrapper_e472.py rank "${common[@]}" --config "$RANK_CFG" \
  --fit "$FIT_OUT" --fit-sha256 "$FIT_SHA" --calibration "$CALIBRATION_OUT" \
  --calibration-sha256 "$CALIBRATION_SHA" --e470-rank-sha256 "$E470_RANK_SHA" \
  --e470-stage-sha256 "$E470_STAGE_SHA" --e470-protocol-sha256 "$E470_PROTOCOL_SHA" \
  --device cuda --output "$RANK_OUT"
```

Use the printed digests from previous phases and independently authenticated exact E470 stage, protocol and terminal digest. The source fixture verifies inventory identity, stricter distinct-query counts, normalized opposite-support exclusions, no held group or labels, complete score arithmetic, zero-scale bitwise parity and opposing full versus partial corrections on the actual inherited ranker. It uses generated records and parameters only. Native execution and grading are separate.
