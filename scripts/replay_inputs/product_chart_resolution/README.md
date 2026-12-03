# E661 · Product-score resolution on a fixed chart

This replay measures the E651 selected operator in product-score units. It reuses the original chart constructor, lexicographic cross-bank rows, hash cycle and first 60 pivoted rows. The owner calls the same authenticated fit-coordinate loader, verifies the earlier safe parents and supplies the E651 aggregate result. The core independently checks its dimensions, cross-row counts and selected prefix-rank census against the authenticated parent. Individual row ordinals are not in the parent receipt. Their reconstruction uses the unchanged deterministic numerical procedure.

For the exact selected operator T and stored inverse proposal B, the interval bound is on I−TB. If its Frobenius upper bound e is below one, T is invertible. An independently enclosed product score energy for each B column gives

```text
P(x) ≤ sqrt(sum_j P(B e_j)^2) / (1−e) · ‖T x‖₂.
```

For the energy, write the query-side projected factor as a and the key-side factor of one B column as v. Independently averaging the query and bank uses the query moment E[aaᵀ]. For a bank of w keys, the mean over distinct ordered key pairs of their squared score difference is 2/(w−1) times the sum of the squared centered scores. The calculation centers each bank first, then averages uniformly across banks. Duplicate key occurrences remain separate positions. Interval multiplication, sums and square roots enclose the exact-real result from the stored dyadics.

The maximum directed column amplification supplies one fixed witness. Its coefficient vector stays in exact factored form as the product of the selected stored B column and a positive binary64 scale. The scale is the largest representable value at most the exact dose cap times the registered slack, admitted only if its complete product RMS interval lies in [0.999ρ,ρ]. Every selected score difference is enclosed after scaling. All-zero quantization requires a strict raw half-step inequality. The reconstruction bound uses the Euclidean norm of the stated per-score noise box. Unresolved resolutions remain in the report.

The output contains only geometry counts, interval scalars and decision flags. It describes a hypothetical quantizer applied directly to the edited residual score contrasts. Source geometry, factor conditioning and coefficients are inherited from the declared E651 chart. No selected-row, inverse-column, original-score or source-feature arrays are exported. The experiment does not measure live logit rounding, signs, fitted transfer or relevance.

## Generated replay

Use Python 3.11 with NumPy, SciPy and threadpoolctl. The pinned parent modules are copied without modification. The small fixture reconstructs each ordered-pair energy with independent rational arithmetic. A diagonal example discriminates ambiguity, unresolved and recovery, including exact threshold ties. A noncommuting example checks that a favorable bound on BT is insufficient.

```sh
shasum -a 256 -c E661_CORE.sha256
python3.11 -B fixture_e661.py
python3.11 -B fixture_e661.py --full
```

The full replay runs both E651 and E661 on 470 invented query occurrences, 235 banks and 11,794 key occurrences. It verifies the full 23,118-row cross-design and the fixed 60 selected observations. The checked receipt records the local run. Exact interval endpoints may change with a different BLAS implementation because the proposed chart and inverse are stored binary64 values. Every proposed output must pass its local outward interval checks. The owner-only native wrapper is separate from this generated core package.
