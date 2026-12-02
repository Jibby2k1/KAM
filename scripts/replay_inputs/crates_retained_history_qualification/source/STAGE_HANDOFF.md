# E253 source replay handoff

Extract the source archive into a fresh directory and verify every staged input. The archived E250 source code and safe count receipts are included. Supply the exact separate private E250 roster with the matching raw and canonical pin. No other private E250 files are needed.

```sh
sha256sum -c E253_STAGE.sha256
sha256sum -c PRE_METADATA_E253.sha256
python3.11 -B fixture_e253.py | diff - fixture-generated.json
python3.11 -B capture_e253.py --roster "$E250_FROZEN_PRIVATE_ROSTER" --verify-roster-only
python3.11 -B capture_e253.py --roster "$E250_FROZEN_PRIVATE_ROSTER" --output "$FRESH_PRIVATE_OUTPUT"
```

The first command that can make a request is the last one shown. It will start with 36 fresh current-owner responses. The workflow opens release histories only on complete exact ownership and separately records the matching owner receipt. The original role grouping and 36 roster entries are fixed for all later calls. Both full history rounds and the final owner rechecks use newly retrieved HTTP200 bodies. Up to 216 successful responses and 16 additional retries can fit. The 96 MiB cumulative cap and 25-minute time cap are enforced alongside the revised per-response sizes. The typed 512-record limit and full dual-clock/qualitative source constraints remain those of the E250 source.

Only `aggregate-safe.json` and `current-owners-safe.json`, when present, are intended for count-only readback. Transport ledgers, payloads and the identity roster remain private. Preserve any earlier failure and distinguish fresh owner drift, transport error and the typed panel's capacity verdict. The generated fixture proves the enlarged byte route accepts a 671,163-byte sparse witness and still rejects an oversized body or a 513-row typed history. It reaches a complete synthetic 216-response pass and exercises both source stops.
