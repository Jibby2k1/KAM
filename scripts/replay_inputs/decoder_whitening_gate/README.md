# E169 · Development rank and ridge-floor stop

E169 stopped at its preregistered development qualification. The three routed 32D feature streams had empirical numerical ranks of 11, 10, and 30 at the registered relative cutoff. Every within-K1 dense stream reached numerical rank 32. All six streams exceeded the permitted eight eigenvalues at or below the tied ridge mass. The generated numerical and causality fixtures passed. [Frozen protocol](PROTOCOL.md) · [Qualification receipt](receipts/qualification-summary.json)

| Frozen K1 seed | Route rank | Dense rank | Route at or below ridge | Dense at or below ridge |
| --- | ---: | ---: | ---: | ---: |
| 658621 | 11 | 32 | 26 | 23 |
| 658639 | 10 | 32 | 29 | 21 |
| 658663 | 30 | 32 | 24 | 18 |

The source was 64 freshly generated development episodes from the registered eight-symbol source. The gate used the uncentered second moment of the causal 32D features. For each branch it counted eigenvalues above `1e-8 * λmax` and at or below `0.05 * trace(S) / 32`. The gate also required a transform condition number at most 100,000. The independent readback used direct float64 SVD of those same development features, recovered all six counts, and agreed on the spectra to within `1.05e-14` relative to the leading eigenvalue. [Independent readback](receipts/independent-rank-readback.json)

These ranks characterize the observed, projected, normalized feature streams at the stated cutoff. E166 measured the separate parameter map. E169 formed candidate maps to check the development thresholds, then stopped before approving any map or generating held episodes. Absolute route-loss improvement, early post-switch performance, and late retained performance remain unmeasured. The development summary omits generated episode identities and binds the exact private original receipt by SHA-256.

## Verification and replay

The package-only verifier checks file hashes and rederives the six gate results from the aggregate spectra with Python 3.11 and the standard library.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The one-thread offline replay requires Python 3.11.18, NumPy 2.4.6, PyTorch 2.10.0, and the original pinned dependencies listed in `design.json`. The authorized E163 root must include its original source and held receipt. The authorized E166 root must include the frozen proposal, original design and held receipt, and verified public package. The checkpoint root requires `manifest.json` and the six `K1-SEED/4096.pt` and `T1-SEED/4096.pt` files specified in the commitments. The dev encoding loads the three K1 checkpoints and the inherited verification hashes all six. The replay runs the frozen dev stage in an isolated temporary directory and checks the independent SVD on the regenerated development features.

```sh
python3.11 -B "$PACKAGE/replay.py" \
  --e163-root "$AUTHORIZED_ORIGINAL_E163" \
  --e166-root "$AUTHORIZED_ORIGINAL_E166" \
  --checkout "$PINNED_KAM_CHECKOUT" \
  --checkpoint-root "$AUTHORIZED_MATCHED_DECODERS"
```
