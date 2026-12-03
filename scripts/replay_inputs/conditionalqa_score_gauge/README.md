# ConditionalQA score geometry under a dual-coordinate gauge

The owner-local diagnostic compares three frozen score fields on the whole archived E580 panel. It authenticates the original feature carriers, same occurrence order, E495 matrices, FP64 score bits, and stable full ranks first. It then compares the original representation with a diagonal dyadic reparameterization of the postprojection query and inverse reparameterization of the keys. The same raw E5 input path gives the same observable score function and local Fisher if the technical checks pass. The centered postprojection query covariance may have a different spectrum after the coordinate change. E598 proves the corresponding covariance/Fisher relation in exact arithmetic for a general invertible gauge.

Nothing is trained and the scorer accepts only label-free configuration paths. Cryptographic authentication reads the original blind token archive bytes locally. The only decoded NPZ members from that archive are the occurrence pointers and query/key feature references. The owner key, token payload arrays, lexical feature files, fit projectors and original publisher test are outside the stage. The output contains aggregate summaries, original parent file commitments and count denominators. It stays owner-local until reviewed.

## Verification

Extract the [exact registered source archive](E603_SOURCE_V1.tar.gz) before replaying the owner receipt. Its stage manifest commits to the original documentation bytes. The readable copy here has a whitespace correction.

Requires Python 3.11, NumPy and threadpoolctl. Use the exact pinned E580 and E495 source directories, which contain no owner rows.

```sh
shasum -a 256 -c E603_STAGE.sha256
python3 -B fixture_e603.py --e580-stage "$E580_STAGE" --e495-stage "$E495_STAGE" | cmp - GENERATED.safe.json
```

The generated test checks the inherited E492 scorer, exact gauge parity, all original ranks and ties, the covariance congruence and geometry shift, separate short-bank and exact-zero Fisher cases, and a deliberately invalid dual transform. An independent exact Fraction calculation checks the Fisher using the half weighted sum over all pairs. The fake token archive makes every payload member except the three fixed occurrence-reference arrays deliberately undecodable. Wrong parent score bytes, ordinal ranks, occurrence geometry, unsupported config paths, and inexact rescale roundtrips all stop.

## Owner-local execution

Use a mode-0600 JSON configuration containing exactly the following absolute canonical paths.

| Key | Purpose |
| --- | --- |
| `e580_stage` | Original source including E580_E581_STAGE.sha256 |
| `e495_stage` | Original source including E495_STAGE.sha256 |
| `fit` | Original E495 certified selection and matrices directory |
| `handoff` | Original E572 panel materialization safe JSON anchored by the protocol |
| `blind` | E572 numeric receipt, pointer archive and opaque index directory |
| `encoding` | Original held E419 encoding receipt and features directory |
| `rank` | Original E580 held rank receipt and immutable rank archive directory |

Use a fresh output under a mode-0700 private parent. The application must finish within 180 seconds and the operator should enforce a 2 GiB RSS cap with the local runner. The program uses at most two BLAS threads.

```sh
E603_SHA=$(shasum -a 256 E603_STAGE.sha256 | cut -d' ' -f1)
python3 -B owner_e603.py --stage-sha256 "$E603_SHA" --config "$EXACT_PRIVATE_CONFIG" --output "$FRESH_PRIVATE_OUTPUT"
```

A successful run prints the complete `geometry.safe.json` digest. Exit on a provenance, historical raw parity or exact gauge mismatch and retain the typed stop. The procedure never changes dtype, re-encodes, fits, repairs scores, renormalizes gauge coordinates, or relaxes an arithmetic gate in response. Any geometry statement is about fixed postprojection coordinates and the tested paths.
