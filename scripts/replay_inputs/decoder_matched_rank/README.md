# E173 · The dense advantage persisted at matched rank eight

On 128 fresh episodes and three frozen K1 checkpoints, dense attention had lower expected negative log-likelihood than route features in all three checkpoints under both predeclared rank-eight projections. Every projected development and held feature stream reached numerical rank eight, and each reduced head used 64 episode-local trainable scalars. The paired intervals resample episodes across the same three frozen checkpoints. [Frozen protocol](PROTOCOL.md) · [Held aggregate](receipts/held-outcome.json)

| Route minus dense expected NLL in nats | First 16 after redraw | Last 16 with no redraw |
| --- | ---: | ---: |
| Native 32D | +0.04187 [0.03142, 0.05258] | +0.07232 [0.06180, 0.08246] |
| Uncentered PCA8 | +0.04081 [0.03044, 0.05146] | +0.06780 [0.05776, 0.07743] |
| Fixed random8 | +0.04209 [0.03047, 0.05388] | +0.07720 [0.06552, 0.08850] |

PCA8 reduced the early gap by 0.00106 nats [0.00058, 0.00156], below the required 0.02-nat reduction. The early and retained noninferiority criteria also missed. PCA8 route changed by +0.00006 [−0.00004, +0.00016] early versus native route, missing the absolute improvement criterion. Both projections met the residual gap decision, and all four reduced arms improved early against frozen logits by the registered margin.

| Arm | Early NLL | Retained NLL |
| --- | ---: | ---: |
| Native route32 | 2.09635 | 1.94309 |
| Native dense32 | 2.05448 | 1.87077 |
| PCA route8 | 2.09641 | 1.94310 |
| PCA dense8 | 2.05560 | 1.87530 |
| Fixed random route8 | 2.09615 | 1.94336 |
| Fixed random dense8 | 2.05405 | 1.86616 |
| Stock frozen logits | 2.18115 | 2.07344 |
| Exact switching-count predictor | 1.07657 | 0.47163 |

The frozen arm reads the stock K1 logits. The count reference computes the exact causal permutation-and-switch posterior under the registered source law and noise. The realized regime, switch boundary, and future observations remain hidden from the predictor at each step. It uses the known source law as a structured reference. The independent short-prefix enumeration agreed to `1.58e-14`, and the pending-label and unseen-suffix fixtures passed exactly. Full-width updates matched E163 exactly and every model arm started with the stock prediction.

All 24 projected development and held streams met the rank-eight gate by covariance eigendecomposition and float64 SVD. The maximum covariance compression error was `6.14e-14`. The maximum held orthogonal online probability and weight roundtrip errors were `6.67e-16` and `1.45e-15`. Every projected row exceeded the normalization floor. Native routed held ranks were 11, 8, and 31. Dense held ranks were 32 for all three. Among the reduced held streams, participation ratios ranged from about 1.01 to 1.38 for route and 1.43 to 4.98 for dense. The persistent gap is specific to these projections, frozen checkpoints, generated episodes, and online update. Equal thresholded numerical rank leaves spectral concentration and predictive information free to differ. [Development checks](receipts/development-summary.json) · [Independent aggregate check](receipts/independent-aggregate-check.json)

## Verify and replay

Use Python 3.11 and the standard library for package checksums, result custody, and aggregate decisions.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The offline exact replay uses one CPU worker, Python 3.11.18, NumPy 2.4.6, and PyTorch 2.10.0. It needs the authorized original E163, E166, and E169 workspaces from `design.json`, the pinned KAM checkout, and the matched-acquisition `manifest.json` with its six `K1-SEED/4096.pt` and `T1-SEED/4096.pt` checkpoint files. The run encodes the three K1 models and checks the hashes of all six files. Development and held run in distinct temporary processes. The replay compares all non-clock aggregate fields, excluding the private development episode identity list, and rebinds the held receipt to the regenerated qualification. It verifies the exact map and held-set commitments. The public bundle contains aggregate results and hashes.

```sh
python3.11 -B "$PACKAGE/replay.py" \
  --e163-root "$AUTHORIZED_E163" \
  --e166-root "$AUTHORIZED_E166" \
  --e169-root "$AUTHORIZED_E169" \
  --checkout "$PINNED_KAM_CHECKOUT" \
  --checkpoint-root "$AUTHORIZED_MATCHED_DECODERS"
```
