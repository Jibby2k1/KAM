# Adaptive matrix-free predictive Fisher replay

The original two-pass result remains frozen and negative. This follow-up uses the same positive absolute class probabilities, centered Jacobian factor, exact dense comparisons, and repository overlap metric. Generated arrays stay in memory. Source and receipts contain the fixture recipes, hashes, selected dimensions, diagnostics, and timing blocks.

## Replay

The parent directory contains the exact original `benchmark.py`, `protocol.json`, and `run-v2/{manifest,summary}.json`. `adaptive.py` validates all four hashes. Use the same NumPy and Python runtime to reproduce the fixture hashes. The repository supplies the pinned LD08 audit functions by Git revision and source hash.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python3.11 -B adaptive.py calibrate --work NEW_RUN --parent PARENT --repo KAM_REPO
python3.11 -B adaptive.py freeze-confirmation --work NEW_RUN --parent PARENT --repo KAM_REPO
python3.11 -B adaptive.py run-confirmation --work NEW_RUN --parent PARENT --repo KAM_REPO
```

The calibration phase uses the original 27 fixture hashes and an already computed exact reference when a trial configuration falls back. Comparative timings start only after the new input hashes are frozen. They include the full exact fallback computation when selected, factor construction, and every adaptive test from resident input Jacobians and probabilities. All arms return six leading vectors. Report accepted-rank-four accuracy and the full rank-six plateau separately where the latter has an external gap. Host wall and process CPU times come from balanced blocks. Untimed tracemalloc measures added Python and NumPy tracked allocations over resident input data, including fallback and certificates. Native BLAS/LAPACK workspaces outside the tracking hook stay outside the measured peak.

## Separation gate

For an orthonormal Ritz basis \(U\), define \(P=I-UU^\top\) and \(C=PFP\). If \(\beta\) bounds \(\lambda_{\max}(C)\), min-max gives \(\lambda_5(F)\le\beta\). With smallest returned rank-four Ritz value \(\theta_4>\beta\), the exact spectral-coordinate residual identity gives normalized angle error at most \(\|FU-U\Theta\|_F/[\sqrt{4}(\theta_4-\beta)]\). The Lean module proves the squared coordinate and summed bounds when its tail separation and residual laws hold. The benchmark separately checks actual complement bounds and projector errors on the accepted generated cases.

The probe fallback uses independent Gaussian columns. For a fixed candidate and a unit leading eigenvector \(v\) of \(C\), \(\|C^2g\|\ge\lambda_{\max}(C)^2|v^\top g|\). If at least one probe has \(|v^\top g|\ge1\), the largest observed norm gives the stated conditional upper bound. The nominal failure probability is \(\operatorname{erf}(1/\sqrt2)^{32}\) per attempt under that Gaussian model. Independent draws across attempted candidates permit a union bound. The finite generated benchmark verifies the realized bounds directly. At a tied boundary, the exact fallback returns a valid representative and the complete plateau is the identifiable subspace.
