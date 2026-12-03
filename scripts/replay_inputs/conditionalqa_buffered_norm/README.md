# E612 · Buffered full-constraint norm brackets

E612 investigates whether a full-constraint solve with a positive buffer yields closer exact bounds on the unrestricted Frobenius norm in the frozen ConditionalQA geometry. E608 remains the incumbent. Its two strict norm brackets were (2.955835825125, 9.608116117824] and (23.229562076000, 213.097923955442] at raw margin floors 0 and 0.1. E612 tests the same 401 twins, 802 raw endpoints and 13,140 directed comparisons in the original 384 coordinates. The bound concerns this fixed label-conditioned panel.

The full normalized optimizer proposes numerical matrices and nonnegative dual multiplier directions. A separate integer-limb calculation checks the actual stored FP32 input values and every endpoint's exact worst signed comparison after rounding each proposal to a dyadic. An endpoint clears its floor only with a strict exact gap. The optional effective-score scale verifies the new margins and Frobenius norm exactly, counts separately from direct feasibility, and leaves the historical anchor untouched.

The lower calculation encloses the original real contraction of the integer multipliers. Writing it as a normalized weighted matrix `C` gives the weak-feasibility inequality
`||W||²_F ≥ 2t(γ − tr C) − t²||C||²_F` for any nonnegative `t`.
The outward contractions and exact rational choice of (t) establish the lower bound independently of numerical convergence. The inherited strict witness ensures the weak minimum and strict infimum coincide by interpolation. The returned decimal endpoints are rounded in opposite conservative directions. The exact squared interval, independent direct and scaled uppers, archived fallback and certified five-percent criterion are available in the aggregate. [Frozen protocol](PROSPECTIVE_E612.md)

## Generated replay

Use a Python 3.11 environment with NumPy, SciPy and threadpoolctl. These commands take code paths only. The small fixture uses known rational optima, an independent direct-score oracle, a capped rescaling, an immutable exact tie, correction activation and a hard wall watchdog check. The descriptive width profile uses seed 612011 and synthetic data. The profile alone makes no prediction about native convergence, runtime or score geometry.

```sh
shasum -a 256 -c E612_STAGE.sha256
python3 -B fixture_e612.py \
  --e608-source "$E608_CODE" --e604-source "$E604_CODE" \
  --e599-source "$E599_CODE" --e583-source "$E583_CODE" \
  --e501-source "$E501_CODE" --e506-source "$E506_CODE" \
  --e510-source "$E510_CODE" | cmp - GENERATED.safe.json
```

Appending `--width-profile` without the comparison runs the generated 802 × 384 profile. Platform-dependent wall/RSS and solver iteration fields are descriptive. The staged `GENERATED_PROFILE.safe.json` contains that profile's verified brackets rather than the matrices.

## Stage v2 receipt compatibility

The unchanged v1 protocol is replayed here. V1 stopped during pre-compute admission because it treated the E583 signed-key row count (6,436) as the expanded E604/E608 comparison count (13,140). V2 authenticates each separately and reconstructs both from the original schema at runtime before starting the optimizer. The safe-history fixture admits the exact three aggregate receipts and rejects each counter with the other namespace's value. Appending `--safe-history "$E583_COMPLETED" "$E604_COMPLETED" "$E608_COMPLETED"` to the generated fixture command and comparing with `SAFE_HISTORY_SCHEMA.safe.json` replays that check. The synthetic width profile is carried forward byte for byte because the fitting and certification code is identical.

## Owner-local replay

Use the exact previously admitted E583 owner config and the authenticated E583, E604 and E608 safe aggregates. Keep the owner config and the fresh output parent private to the owner. All paths must be canonical absolute. The portable watchdog enforces the 900-second wall limit, and the worker checks two numerical threads and a 4 GiB process peak RSS ceiling. Owner replay needs no network or GPU.

```sh
python3 -B guard_e612.py \
  --stage-sha256 "$E612_STAGE_PIN" \
  --e608-source "$E608_CODE" --e608-aggregate "$E608_COMPLETED" \
  --e604-source "$E604_CODE" --e604-aggregate "$E604_COMPLETED" \
  --e599-source "$E599_CODE" \
  --e583-source "$E583_CODE" --e583-aggregate "$E583_COMPLETED" \
  --e583-config "$ORIGINAL_E583_OWNER_CONFIG" --output "$FRESH_E612_OUTPUT"
```

The process prints the SHA-256 of `verified-buffered-brackets.safe.json`. Completed partial certificates under the separate phase time limits can still improve the incumbent. A failed global resource or custody check stops the run. The source audit and generated fixtures establish no native result.
