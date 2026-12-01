# LD01/LD07-E141 · Virtual Gaussian support at copy-address boundaries

The width-64 factored reader was refit under two normalizers and two training distributions. The virtual normalizer assigns uniform emissions outside the observed context on a fixed integer lattice. It uses the same 64-slot match products, address parameters, and 1,024-update warm schedule as the native truncated normalizer. Four fixed additive maps move the same held code identities between edge and interior positions. The normalizers use identical labels and contexts within each training regime. The two regimes share the base innovations and label corruption draws. The direct rectangle estimator uses the same observed answers. [Registered design](DESIGN.md) · [Public protocol and original commitment](protocol-public.json)

## Population directions

The exhaustive lattice reference and analytic partition agree to **1.77 × 10⁻¹⁶** relative error. Maximum partition derivative error is **1.20 × 10⁻¹⁶**, and both fitted-loss gradient fixtures are within **8.01 × 10⁻¹¹** of centered differences.

All 64 expected-mass checks reproduce the registered pattern across clean and noisy labels, four widths, and four edge locations. Native truncated support points outward under IID and Markov distractors. Virtual support gives zero IID slope at the true integer and inward slope under Markov distractors. These are population expected-mass gradients at the true center. The fit minimizes per-row answer log loss from a shared starting point. [Complete sign and fidelity audit](receipts/preflight.json)

## Held address recovery

| Training distractors | Virtual minus native unclipped edge exactness | Edge minus interior treatment interaction | All 16 exact, native / virtual / direct |
| --- | ---: | ---: | ---: |
| IID | −1.04 pp [−2.60, 0.00] | −0.52 pp [−1.56, 0.00] | 23 / 23 / 48 |
| Markov | +2.08 pp [−1.04, +5.73] | +1.56 pp [−2.08, +5.73] | 31 / 32 / 48 |

Both training distributions miss the edge-rescue, edge-minus-interior mechanism, and fitted-direction gates. Fitted edge centers are inward under both normalizers. Mean outward-oriented error is **−7.64 / −7.89 bins** for IID and **−5.13 / −4.28 bins** for Markov, native and virtual respectively. Both virtual residual inward intervals are below zero. Both paired normalizer differences in real center error include zero. The Markov-minus-IID boundary interaction is **+2.08 pp [−1.56, +6.25]**. The virtual arm in Markov gains one correct address from clipping. The primary boundary readout is unclipped.

Both learned arms under IID miss the 50% complete floor and the 75% worst-code floor. Under Markov both clear the complete floor and miss the worst-code floor. All four learned fits miss the registered noninferiority margins against the direct reference, which recovers every held address in both training distributions. Two fresh 98,304-context clean panels were generated after all fits and direct predictions sealed. [Full readout, per-code intervals, and decisions](receipts/aggregate.json) · [Fit seal](receipts/fit-seal.json) · [Held generation seal](receipts/test-seal.json)

## Verify and replay

The public verifier checks exact source and artifact bytes, population signs, and all empirical decisions. It uses only the Python standard library. Raw contexts, E141 seed values, per-stream match counts, and fit weights stay private.

~~~sh
python3 -B scripts/replay_inputs/factored_address_boundary_factorial/verify_public.py
~~~

An authorized numerical replay needs the original private protocol JSON and its registered SHA-256. The public protocol removes only its internal generator seed values. Stage the exact `boundary.py` and `DESIGN.md` alongside that original protocol in private scratch. Use the adjacent [E136 source package](../factored_address_markov_scale/README.md) as the parent. Both replay phases require NumPy 2.4.6 and one CPU worker. The original fit stage used 31.19 process seconds.

~~~sh
cp "$PACKAGE/boundary.py" "$PACKAGE/DESIGN.md" "$PRIVATE_STAGE/"
cp "$ORIGINAL_PRIVATE_PROTOCOL" "$PRIVATE_STAGE/protocol.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python3.11 -B "$PRIVATE_STAGE/boundary.py" fit --parent "$PARENT" --work "$FRESH_PRIVATE_WORK"
python3.11 -B "$PRIVATE_STAGE/boundary.py" test --parent "$PARENT" --work "$FRESH_PRIVATE_WORK"
~~~
