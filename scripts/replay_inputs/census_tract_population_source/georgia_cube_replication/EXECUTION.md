# Replaying the Georgia source-only gate

Use an isolated owner-only package with the exact published checksum list. Keep the archive, key, role artifacts and output directories at mode 0600/0700 as appropriate. Place the original published Census source, field projection, Ohio renderer, numerical response code, Texas role source, causal geometry, layer-8 source and propagation source on the trusted module path. The qualification command rehashes the archived code it uses. These imports provide code and the earlier public schema. No protected Ohio or Texas files are inputs.

The Georgia archive checksum and the metadata lock accompany the package. Its whole-file SHA-256 was independently checked against the locally acquired file, while the 22-byte end record and 334-byte central directory matched exact publisher 206 responses. Build the lock from owner-captured archive bytes and HTTP headers using `build_georgia_lock.py`. The only permitted publisher archive is [the official Georgia legacy release](https://www2.census.gov/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171/Georgia/).

## Generated checks

Verify a generated Georgia ZIP with recognized county/tract identities and irrelevant members. Verify paired-count and archive-authentication failures. Run exact tokenization of a wholly invented 24-county panel, require exact source geometry through the linked menus and complete mirrored grids, and verify that a 23-county panel issues no views. Use the same approved model config, tokenizer, tokenizer config and model receipt as Texas. The fixture never loads weights.

```sh
python3 -BWerror fixture_georgia.py --tokenizer-root "$APPROVED_TOKENIZER_ROOT"
```

## Structural count then separate role

Count before rendering. The count writes just one safe receipt and never opens a key or tokenizer.

```sh
sha256sum --strict --check SOURCE.sha256
python3 -BWerror qualify_georgia.py capacity --archive "$OWNER_GA_ARCHIVE" \
    --stage-sha256 "$PUBLISHED_STAGE_SHA" --output "$OWNER_DIR/georgia-structural.safe.json"
```

Separately authorize this exact published stage and source-specific scope before attempting the 24-family role. Pass the independently verified structural aggregate digest and the precommitted owner key. The capacity replay must reproduce the exact structural result. If all four six-county quotas pass, the source role writes 864 opaque worker rows and the geometry under `worker/`, and separate true orientation to `owner/`. The safe receipt alone may leave custody. A family/order geometry failure that prevents the complete role produces just the safe source receipt.

```sh
python3 -BWerror qualify_georgia.py issue --archive "$OWNER_GA_ARCHIVE" \
    --stage-sha256 "$PUBLISHED_STAGE_SHA" --output "$OWNER_DIR/georgia-role" \
    --capacity "$OWNER_DIR/georgia-structural.safe.json" --capacity-sha256 "$VERIFIED_STRUCTURAL_SHA" \
    --registration-sha256 04e45d0ab6fc5184e9147d31f8a8422367fc2022b22cc8cf4fea3ef31c37689b \
    --key "$OWNER_GEORGIA_KEY" --tokenizer-root "$APPROVED_TOKENIZER_ROOT"
```

Role issuance leaves all scoring unauthorized. A separate native registration chooses the uniform RTX runtime, performs generated precision/fidelity checks and binds the exact new source and custody fingerprints. Do not stage any protected earlier source or labels in this package.
