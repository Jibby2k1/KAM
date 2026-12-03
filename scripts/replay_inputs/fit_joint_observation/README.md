# E651 fit-null observation recovery

`observe_e651.investigate(query,banks,deadline)` consumes the unchanged output of `owner_e640.authorize_numeric_source`. It enforces the old fit geometry and returns one aggregate dictionary. The caller handles owner authorization, exact ancestor manifests, two-thread limits, deadline and safe-only release. No chart factors, selected row IDs, source ordering or exact per-dyad scores are serialized. Call this function after the source method authenticates E634 geometry, E620 full fit admission, E615 reference and the E495 old-fit feature/tape chain.

The E640 helper copies are exact under stage manifest `2cde4bb81ef3251ef300ad5f55d6560cacedc6259f2b7c4cafc0907b9a77bd86`. From the same QR construction E651 freezes all 60 directions in the last complete QR block. One hash-ordered cycle reassigns both query sides to each successor bank and preserves both uniform component-level marginals. Pivoted QR proposes 60 rows. The comparison takes the equally sized fixed spread in the original scalar row order. Both use the same directed certificate on the exact stored factors. Numerical rank diagnostics share one absolute cutoff from the complete cross-frame largest nominal singular value times `2^-30`, so prefix counts have the same scale.

The primary phase uses the exact E620 outward helpers to enclose `T_{il}=q_iᵀ L C_l (k_j−k_0)` for the selected dyads. No certifier sees only a rounded dense surrogate. A successful finite enclosure with `e≥‖I−BT‖_F` and `e<1` proves `‖T x‖₂ ≥ (1−e)‖x‖₂ / ‖B‖_F`. Independently the old own-bank map `A0` gets exact-factor outward entry bounds and a Frobenius upper `U0`. When the lower cross gain is above `U0`, 60 new scalars are both sufficient and necessary to meet that particular gain on this stored chart, even if the old stored responses have nonzero rank. The existence and minimum observation count for an abstract exact-null chart are separate rank–nullity statements. The output gives no certificate for arbitrary rank-six perturbations or any model behavior.

The generated 60-dimensional pivoted certificate has lower gain `0.0020118666`, residual Frobenius upper `9.83e−12`, and old operator upper `1.803e−13`. The canonical control has no positive certificate in this generated example. Its finite result is a diagnostic of this row policy and geometry. `generated-full-final.safe.json` records the local generated aggregate with numeric bounds. It is illustrative and may differ slightly under another QR/BLAS implementation. The replay receipt checks the fixed structural conclusions and independent rational oracle rather than requiring all floating bounds to have identical bytes.

## Generated replay

Use Python 3.11, NumPy, SciPy and `threadpoolctl`.

```sh
shasum -a 256 -c E651_CORE.sha256
python3 -B fixture_e651.py | cmp - generated.safe.json
```

The exact check reconstructs the chart rows in rational arithmetic for a small independent fixture, verifies an exact nonzero determinant and encloses the inverse residual. A truly singular admitted interval with a full-rank nominal proposal fails the certificate, as does a bad proposed inverse. The generated full count-scale role has invented coordinates and 28 explicit exact zero rows from repeated keys. No original assets enter this replay.
