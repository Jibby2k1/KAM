# E499 owner-local endpoint-scale oracle replay

The replay uses the original E471 ordinary `true` and `conditional` scores with the E484 exact stored-direction audit. Both original blind rank artifacts must authenticate with the unchanged E471 owner verifier. No E486 training arms enter this diagnostic. Open E466 owner keys only after both blind input checks and exact overlap with the original zero-correction block. The 772 source pairs and five original seeds stay fixed. [Frozen protocol](PROSPECTIVE_E499.md)

The exact native comparison at ratio 1 must reproduce the E471 and E484 original source partitions and strict rates. E499 independently requires the ordinary and conditional directed score vector to agree across every candidate on every matched pair at that ratio. Any stored mismatch stops. Under exact positive arithmetic all within-row orders, ties and native rankings are stable across all ratios. The selected original rank lists also have an independent integer check at the registered band endpoints.

Run Python 3.11+ with NumPy. Verify the archive pin and stage manifest. The generated replay checks exact ratio-one E471/E484 parity, cutoff ties, both exact sweep bands, global reciprocal orientation, one-ULP drift rejection and separation of blind validation from owner labels. No native rows or results are needed for the fixture.

```sh
shasum -a 256 -c E499_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B fixture_e499.py /absolute/e484/source /absolute/e471/source > generated-replay.json
cmp generated-replay.json GENERATED_E499.safe.json
```

## Protected owner run

Use exact existing immutable receipts, unchanged parent source directories, original owner-only numeric files, and a fresh output path. The `--stock-selection`, `--fit`, and `--calibration` options take original safe JSON files. `--stock` and `--corrected` take the blind numeric directories. `--e471-grade` and `--e484-grade` take the completed original grade receipts. Preserve external receipt checksums. Stdout prints only the final aggregate digest.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B owner_e499.py \
  --stage-sha256 "$E499_STAGE_PIN" \
  --e484-source /absolute/e484/source --e484-grade /absolute/owner/e484.safe.json --e484-grade-sha256 "$E484_GRADE_PIN" \
  --e471-source /absolute/e471/source --e471-grade /absolute/owner/e471.safe.json --e471-grade-sha256 "$E471_GRADE_PIN" \
  --stock /absolute/owner/e470-rank --stock-sha256 "$E470_RANK_PIN" \
  --corrected /absolute/owner/e472-rank --corrected-sha256 "$E472_RANK_PIN" \
  --e470-stage-sha256 "$E470_STAGE_PIN" --e470-protocol-sha256 "$E470_PROTOCOL_PIN" \
  --e472-stage-sha256 "$E472_STAGE_PIN" --e472-protocol-sha256 "$E472_PROTOCOL_PIN" \
  --stock-selection /absolute/owner/e451-selection.safe.json \
  --fit /absolute/owner/e472-fit.safe.json --fit-sha256 "$E472_FIT_PIN" \
  --calibration /absolute/owner/e472-calibration.safe.json --calibration-sha256 "$E472_CALIBRATION_PIN" \
  --tokens /absolute/owner/e466/tokens --materialization /absolute/owner/e466/materialization.safe.json \
  --owner /absolute/owner/e466/owner-private --output /absolute/owner/new-e499.safe.json
```

Each scope reports native strict and nominal oracle counts, ordinal robustness over every positive ratio and individual existence of some positive ratio. Individual witnesses can use different ratios. The two registered bands are $[9/10,10/9]$ and $[1/2,2]$. The cohort envelope uses one fixed ratio across all cases and seeds and includes exact boundaries and open intervals. We report allowed range extrema for each method and for their paired same-ratio difference. These descriptive ranges do not choose a ratio for future inference or alter the E471 decision. The report contains no row-level ratios, keys, labels or scores. E498 proves the positive interval and ordinal scope in Lean.
