# E599 · ConditionalQA norm–rank witness

This source-only stage measures what a finite nonnegative weighted combination of the **existing** ConditionalQA raw comparisons can force about the Frobenius norm of a shared residual. All 401 twins, exact archived E5 feature coordinates, candidate ordinals, fixed identity baseline, and directed exclusive support comparisons come from E581/E583. E599 conditions on the same labels after the earlier predictive and capacity results were sealed. It supplies a necessary-norm lower bound, not a new learned score or prediction.

The sealed floor/rank grid is 0, 0.1, 0.25 by 1, 2, 4, 8, 16, 32, 64, full. The zero floor is a weak relaxation of the strict prior raw ranking metric. A valid lower bound at any rank excludes that class only below a specific norm budget. A fixed low-rank truncation miss does not itself constrain what another residual of the same rank can achieve. E599 assesses neither top-five support delivery nor optimizer behavior.

## Exact calculation

Normalize the nonnegative integer multipliers by their exact positive mass. The resulting witness matrix is `C = Σ_j a_j q_j d_jᵀ`, and the identity baseline gives the weighted deficit `S = γ − tr(C)`. E593 bounds the Frobenius pairing of `W` and `C` by the Frobenius norm of `W` times the square root of the top-r singular energy of `C`. The report's positive bound `L` satisfies `L² U_hi < S_lo²` in exact rational arithmetic, with a positive lower bound `S_lo` and a verified energy upper bound `U_hi`. Every fitting matrix then has Frobenius norm strictly greater than `L`. The 12-digit rounding is strictly downward even when the threshold lies exactly on the grid.

The fixed uniform rule and up to six numerical trials propose multipliers. Verification starts after nonnegative integer rounding. The outward matrix products use the unchanged bounded integer-limb E584 source. Symmetric Gram reconstruction and orthogonality residuals independently bound the error of the literal binary64 spectral proposals. Direct outward Frobenius evaluation supplies a fallback. The proof starts at the stored FP32 coordinates. [Frozen computation and scope](PROSPECTIVE_E599.md)

## Generated replay

Use Python 3.11, NumPy and threadpoolctl.

```sh
shasum -a 256 -c E599_STAGE.sha256
python3 -B fixture_e599.py | cmp - GENERATED.safe.json
```

Independent Fraction contractions exercise signed cancellation, nonuniform integer weights and a FP32 subnormal. Exact rational singular spectra check upper bounds with a correct, intentionally wrong, and absent eigensolver result. The end-to-end generated case checks 24 strict bounds and rejects forged rounding or mismatched source commitments. The optional `python3 -B fixture_e599.py --width-profile` runs a generated 802-endpoint, width-384 workload with 20,050 comparisons. Seven complete trial certificates took 12.26 seconds locally in one two-thread profile. This is a resource sanity check for that generated workload.

## Separate authorized owner-local execution

Use the same unchanged E583 owner configuration and exact original E583 source paths. The config is owner-only. Use canonical absolute paths, a fresh output under a mode-0700 owner parent, a 480-second external wall watchdog, and 4 GiB RSS monitoring. The runner also checks whole process wall/RSS and caps BLAS at two threads.

```sh
python3 -B owner_e599.py --stage-sha256 "$E599_STAGE_PIN" \
  --e583-source "$E583_CODE" --e583-config "$OWNER_E583_CONFIG" \
  --e583-aggregate "$E583_COMPLETED_CAPACITY" --output "$FRESH_E599_OUTPUT"
```

The runner prints only the SHA-256 of `norm-rank.safe.json`. A source/custody failure stops without support-key access when detected before the key gate. A comparison cap produces an explicit unresolved aggregate. A bounded trial clock leaves already verified witnesses intact.

```sh
python3 -B verify_aggregate_e599.py "$FRESH_E599_OUTPUT/norm-rank.safe.json" \
  --expected-sha256 "$RELEASED_AGGREGATE_PIN"
```

This second process independently verifies each released strict rounded bound and the winning fixed trial from the intermediate aggregate deficit/energy enclosures. Rechecking those enclosures themselves requires the owner-local exact inputs. The release has no per-case scores, keys, coordinates, multiplier arrays or model matrices.
