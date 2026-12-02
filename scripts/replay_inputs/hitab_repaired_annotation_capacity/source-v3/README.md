# E475 · HiTab repaired test source and generated qualification

The only initially scoped native transfer is the repaired `data/test_samples_qualitycheck.jsonl` at Microsoft publisher commit `d179602662b490249baf068a76fbe4137029126e`. Git tree metadata and two header-only raw requests pinned the 1,203,596-byte repaired annotation and the 8,752,343-byte `tables.zip`. The native bodies remain unopened. This package implements the count-only annotation phase. The optional archive/provenance phase is defined in the prospect and has no transfer or reader implementation here.

## Generated replay

Use Python 3.10 or newer and the standard library. The generated fixture validates the formula/reference grammar, exact rational linked operands, stale changed answers, duplicate and ambiguous coordinates/wordings, source scope, 200/60 boundary cases, 256 independent support geometry cases and one-object mocked transport. It does not make network calls or access native data.

```sh
shasum -a 256 -c E475_STAGE.sha256
python3 -B fixture_e475.py | cmp - GENERATED_E475.safe.json
```

## Owner-only, after separate authorization

Run from this stage with fresh canonical absolute output paths. An optional one-GET wrapper enforces the immutable URL and exact bounded bytes, identity encoding, HTTP 200, published raw ETag, media and Git blob. It follows no redirect and has a 35-second total timeout. It writes only the exact private carrier and a safe transport digest. The independent local qualifier reauthenticates mode-0600 custody, body size and Git blob before analyzing. There is no retry or source-switch fallback.

```sh
python3 -B fetch_annotation_e475.py --stage-sha256 "$E475_STAGE_SHA" --output "$NEW_OWNER_CAPTURE"
python3 -B annotation_upper_e475.py --stage-sha256 "$E475_STAGE_SHA" \
  --annotation "$NEW_OWNER_CAPTURE/annotation.private.jsonl" \
  --output "$NEW_PHASE1_COUNT_ONLY_RECEIPT"
```

The first HTTPS request target is exactly `https://raw.githubusercontent.com/microsoft/HiTab/d179602662b490249baf068a76fbe4137029126e/data/test_samples_qualitycheck.jsonl`. If its registered primary optimistic upper bound misses either 200 ordinary or 60 strong qualifying table IDs, this locked track stops without a table archive transfer. A positive count still requires exact raw visible-cell joins and report-level provenance. The still-conditional second object is the `tables.zip` path at the same immutable commit whose content pins are in `SOURCE_LOCK_E475.json`. Its acquisition needs separate authorization. The final gate cannot pass using unknown source dependence. No publishable corpus content, prompts, ranking data or official benchmark performance is emitted.


## Exact-package source schema sensitivity

The original v2 parser stopped before a corpus count. Exactly one StatCan question is a singleton string list. This source-schema sensitivity unwraps the singleton before applying the unchanged wording validator. All other nonstring question shapes still stop. It uses the already sealed exact bytes without a second content request. The formula, support and 200/60 capacity conditions are unchanged.
