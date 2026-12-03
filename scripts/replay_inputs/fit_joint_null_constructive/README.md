# E640 · Stored rank-at-most-six fit-null witness

The E634 dimension result establishes an exact null family on the original fit geometry. E640 proposes one stored numerical witness with two binary64 factors, audits their exact real product at the E620 reference RMS dose, and measures ordering and conditional-softmax consequences. The independent off-bank control is a certified signed comparison from the same fit reference marginals. An observed off-bank change at fixed dose supplies a finite mechanism example. The prepared witness does not establish a minimum rank or what a trained model uses.

## Generated replay

Use Python 3.11 with NumPy, SciPy and `threadpoolctl`. The replay fixture uses invented binary32 vectors with the published aggregate native dimensions. It includes a separate exhaustive-rational score calculation for small banks, a high-precision independent softmax check, near-null tie changes, incorrect scaling and nonnull controls. It verifies that only a successful certificate can create a private two-factor file.

```sh
shasum -a 256 -c E640_STAGE.sha256
python3.11 -B fixture_e640.py | cmp - generated.safe.json
```

## Separately authorized owner run

Use exact canonical original E634/E620/E615/E495 artifacts, same fit coordinates and frozen ancestor roots. The run accepts no support, tune, held, learned matrix, or model inputs. `--output` is a fresh directory under a canonical current-owner mode-0700 parent. The guard limits the job to 900 seconds and two numerical threads. Local checks cap process peak RSS at 4 GiB.

```sh
python3.11 -B guard_e640.py --stage-sha256 "$E640_STAGE_SHA" \
  --e634-safe "$E634_SAFE" --e620-source "$E620_SOURCE" --e620-safe "$E620_SAFE" \
  --e615-source "$E615_SOURCE" --e615-aggregate "$E615_SAFE" \
  --e495-source "$E495_SOURCE" --e495-proof "$E495_PROOF" --e495-fit "$E495_FIT" \
  --parents "$E495_PARENT_ROOT" --e450-handoff "$E450_HANDOFF" \
  --fit-tokens "$EXACT_FIT_TOKENS" --fit-features "$EXACT_FIT_FEATURES" \
  --output "$FRESH_OWNER_OUTPUT"
```

The program prints the digest of `constructive-null.safe.json`. A complete certificate also commits `factors.private.npz`, whose two arrays `left:[384,6]` and `right:[6,384]` are both `<f8`. Their exact product defines the certified residual. The factor archive stays owner-local. A quantitative miss retains its aggregate and emits no factors. A malformed source or blocked numerical certificate emits a typed count-only receipt when output custody permits. Outcome interpretation and the locked thresholds are specified in the prospect.
