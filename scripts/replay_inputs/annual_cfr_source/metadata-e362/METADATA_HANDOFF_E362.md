# E362 annual CFR metadata handoff

The original [source protocol](PROSPECTIVE_E362.md) and [fixed frame](FRAME_E362.json) are unchanged. This stage only reads the locked directory listings and XML response headers. Local tests exercised generated responses, both phase boundaries, and owner-only receipt creation. A format-only check compared the same listing row shape in the previously archived E140 publisher directory HTML. The checked format uses three visible cells, `data-name`, `data-date`, `data-size` and a root-relative hyperlink. The E362 native targets remain unqueried.

## Owner commissioning run

Verify `METADATA_STAGE.sha256` against the supplied pin, then verify all files under it. The new output directory must be absent. Proceed only after authorization is recorded for the exact fixed requests.

```bash
sha256sum -c METADATA_STAGE.sha256
python3 -B fixture_metadata_e362.py
python3 -B capture_metadata_e362.py --phase commissioning --output "$fresh_owner_metadata_directory"
```

This phase requests four title-directory pages and, once each exact publisher row qualifies, four matching XML HEADs. The client requires one direct HTTPS connection per request and consumes serially. It keeps noncanonical framing, oversized records, gzip or other content encodings, authentication or redirect responses, cookies, range headers, ambiguous source aliases, parser mismatches, and size disagreements as terminal metadata failures. There are no body, mirror or retry paths for an XML volume. It preserves both the rounded listing size and exact HEAD Content-Length. Its conservative compatibility check admits consistent decimal or binary display rounding.

Each private response is stored atomically at `*.private.http` with owner-only permissions. Its adjacent `*.private.json` binds the exact captured bytes, capture UTC and source. A stopped request may leave a bounded prefix, flagged by completion status. No redirect location or other alternate destination is followed or copied into the safe summary. Phase status and aggregate budget counts are in `transport.safe.json`. The edition body and exact printed revision date remain unverified at Stage A. This program supplies metadata custody and estimated volume capacity only.

## Higher phases

No replication command can issue a request unless the original commissioning metadata pass and subsequent positive source-only body receipt are both present at independent SHA-256 pins. The later source qualification receipt must verify the four actual volumes and the frozen source floor, and certify that the replication XML role remains closed. The minimum shape for this later receipt is

```json
{
  "study": "kam-e362-govinfo-annual-cfr-v1",
  "phase": "commissioning",
  "status": "source-qualified",
  "frame_sha256": "<exact original frame SHA-256>",
  "protocol_sha256": "<exact original prospective SHA-256>",
  "commissioning_metadata_sha256": "<exact commissioning transport.safe.json SHA-256>",
  "complete_volume_objects_verified": 4,
  "semantic_unit_class_count": "<actual integer, 2 or 3>",
  "replication_xml_opened": false,
  "matched_pairs_by_title": {"13": "<actual integer at least 2>", "16": "<actual integer at least 2>"}
}
```

The two counts must sum to at least six. Later source work must independently emit this receipt from the qualified native parses. The placeholders are schema descriptions. The replication CLI takes `--commissioning-metadata`, `--commissioning-metadata-sha256`, `--commissioning-source`, and `--commissioning-source-sha256` alongside `--phase replication` and a new output directory. Source body acquisition, archive-publication claims, and model scoring remain separate tasks.
