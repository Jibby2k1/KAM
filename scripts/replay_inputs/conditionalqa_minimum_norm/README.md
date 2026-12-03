# E604 · ConditionalQA necessary norm and feasible upper

E604 measures the minimum unrestricted Frobenius norm needed to give every original E583 exclusive comparison a common raw margin under its fixed identity baseline. It uses the same 401 twin groups, 802 raw endpoints and stored FP32 feature coordinates. The fixed exact floors are 0, 0.01, 0.025, 0.05 and 0.1. The results condition on the original source labels sealed under E581 and E583. They do not estimate learned generalization or top-five completion.

Let each signed comparison have matrix A_j and baseline margin b_j. For any λ_j≥0, feasibility implies

    ||W||_F² ≥ 2〈W,C〉_F − ||C||_F² ≥ 2 Σ_j λ_j (γ − b_j) − ||C||_F²,
    C = Σ_j λ_j A_j.

The fixed matrix-free numerical optimizer proposes λ. Its best iterates, the uniform trial and the positive baseline-deficit trials are rounded to nonnegative integer directions. The E599 outward contraction reconstructs the exact signed contrast matrix enclosure on those integers. The fixed identity baseline makes the weighted correction γ−tr(C) after normalizing the positive mass. A rational ray scale converts a positive deficit lower endpoint and a verified Frobenius energy upper endpoint to a conservative squared dual lower bound. Fixed rounding makes every positive norm floor strictly smaller than the true requirement. All witnesses remain valid when the numerical solver fails to converge. A gap to the feasible upper is unresolved room, even with exact arithmetic.

Optional E583 replay verifies every historical exact raw-certificate field and independently checks all original exclusive gaps. If the smallest positive raw margin is m, multiplying the full score by t=max(1,γ/m) makes the floor feasible. The resulting residual is t(I+W₀)−I, whose norm is exactly verified in two ways and rounded upward. The historical receipt contains no residual matrix hash, so this stage separately hashes the regenerated dyadic wire. This scaling is valid at unrestricted rank. Adding the identity term may change rank. At zero, the weak optimum is the infimum over strictly positive fits when the strict historical witness exists. [Frozen computation](PROSPECTIVE_E604.md)

## Generated replay

Use Python 3.11 with NumPy, SciPy, and threadpoolctl and the exact prior source directories. Checks include 405 rational completing-square instances, operator–adjoint and derivative parity, five known analytic optima, all fixed decimal bounds, source certificate tampering, and independent exact scale-gap and Frobenius identities. A pinned source-only E583 fixture regenerates the proposal and verifies the same endpoint score geometry.

```sh
shasum -a 256 -c E604_STAGE.sha256
python3 -B fixture_e604.py \
  --e599-source "$E599_CODE" --e583-source "$E583_CODE" \
  --e501-source "$E501_CODE" --e506-source "$E506_CODE" \
  --e510-source "$E510_CODE" | cmp - GENERATED.safe.json
```

Appending `--width-profile` before the pipe and omitting the byte comparison runs a descriptive generated 802×384 resource profile.

## Separate authorized owner-local execution

Use the unchanged E583 owner-only config and the completed exact E583 capacity receipt. All paths must be canonical absolute. Use a fresh output under an owner-only parent with an external 720-second wall watchdog and 4 GiB RSS monitor. Code enforces the corresponding whole-run limits and two BLAS threads. Omit `--include-scaled-upper` for the lower-only stage.

```sh
python3 -B owner_e604.py --stage-sha256 "$E604_STAGE_PIN" \
  --e599-source "$E599_CODE" --e583-source "$E583_CODE" \
  --e583-config "$OWNER_E583_CONFIG" --e583-aggregate "$E583_COMPLETED_CAPACITY" \
  --output "$FRESH_E604_OUTPUT" --include-scaled-upper
```

The runner only prints the emitted aggregate SHA-256. The exact fractions and source pins are in `minimum-norm.safe.json`. The numeric proposals, individual score vectors, source rows, multiplier arrays and residual matrices stay in memory inside the owner process. Failed optional upper replay leaves independently verified lower evidence intact.
