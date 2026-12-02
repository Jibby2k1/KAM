# E488 owner-local source census

This stage tests whether an unchanged question can be observed across two authored AWS cutoff snapshots with either a possible answer reversal or a stable answer. The count uses both chronology and the answer text. A wording difference alone does not qualify a reversal. A timestamp change alone does not qualify a stable control. The census also counts repeated cases where the author kept the entire four-option question and order identical but changed the correct label. Those cases can distinguish a response to the cutoff from a response to an option, position or wording change.

A capacity pass requires at least **200 distinct eligible entity components** and a disjoint assignment of at least **60 possible changes and 60 possible stable controls**. The stage also requires the paper's open-record counts of 427 and 550 to match the pinned files. Both grouping algorithms must agree on the exact row partition, including components linked through duplicates or rows ineligible as endpoints. Counts use union across exact IDs, case-folded entity names and case-folded question text. The two strata need disjoint components. The finer entity/concept/attribute counts are diagnostic.

The prospect remains unchanged. It describes a later same-inventory, cutoff-only reversal comparison and the separate need for independently dated publisher evidence. This stage writes only sealed raw author objects in owner custody and scalar census outputs. It does not qualify the evidence joins, emit derived text, train or evaluate a model, or contact the AWS evidence archive. The annotation release limits use to academic and scientific reproducibility and explicitly excludes model training. [Author terms](https://github.com/amazon-science/evolveQA/blob/2deea4042935b44b06c19c6dfed19ce25d928887/README.md#license)

## Generated tests

Python 3.9 or later and the standard library suffice. The tests exercise the threshold and adjacent misses, shared components, chronological window boundaries, same-option label reversals, malformed inputs and 729 graph partitions checked against an independent transitive-closure oracle. The mocked subprocess exercises exact command construction, two success formats and 16 refusals. A generated end-to-end owner path independently verifies hashes, refusal cleanup, output modes and direct census ingestion. No network is used by the tests.

```sh
shasum -a 256 -c E488_STAGE.sha256
python3 -B fixture_e488.py | cmp - GENERATED_E488.safe.json
```

## Owner command after separate exact acquisition authorization

Use a fresh absolute canonical output directory plus a fresh absolute census receipt path. On the provisioned workstation, the system cURL must be at least 8.4.0 for streaming size enforcement. It runs with config disabled, no proxies, no ambient credentials, HTTPS identity encoding, no redirects and no retries. One GET per registered snapshot can be made, for an exact combined 1,545,077-byte body ceiling. Per-object cURL connect and overall time limits are 8 and 22 seconds. The combined capture budget is 50 seconds. A status, media, length, encoding, ETag value or Git blob mismatch prevents the two-object export. The ETag digest pin is compared after removing standard quotation syntax and any weak marker. The immutable Git blob hashes independently commit exact response bytes.

```sh
python3 -B capture_e488.py --stage-sha256 "$E488_STAGE_SHA" --output "$NEW_CAPTURE"
python3 -B census_e488.py --stage-sha256 "$E488_STAGE_SHA" --capture "$NEW_CAPTURE" \
  --transport-sha256 "$CAPTURE_RECEIPT_SHA" --output "$NEW_CENSUS_RECEIPT"
```

The first command prints only the SHA-256 of transport.safe.json. The second verifies that exact receipt and both independently rechecked owner-mode source files, then prints only the census receipt SHA-256. Transport success and the generated fixture do not establish any native source capacity. A capacity miss ends the stage. A capacity pass supports a separately authorized, exact-date evidence join proposal.
