# arXiv version metadata source check

E313 checked whether narrowly scoped official arXiv responses could support a future temporal science benchmark. The first and only frozen Phase A request was a HEAD to the official Atom query service for the explicitly versioned v1 metadata role. It returned HTTP 403. The preregistered transport stop left the other six planned routes unattempted. The response provided no admitted metadata and the study read zero application body bytes. Phase B has no admission. The receipt records the HTTP status received by the client. It does not determine why the status occurred or how other routes would have responded.

This source has three distinct clocks. Atom entry dates describe submission or processing, the OAI datestamp describes metadata maintenance, and a version-specific RSS item documents an announcement date. An announcement stamp may specify a day rather than exact instant of public availability. Historical title and abstract reproduction, valid changed and stable cases, textual cue sufficiency, and historical announcement coverage remain unmeasured. No paper, source body, PDF, or model outcome entered E313. The prospective protocol links the publisher's field definitions and usage terms.

The tracked KAM repository screen found 23 cited base identifiers across 19 files and zero declared arXiv ingestion markers in the inspected commit. This is a prior-use screen for the tracked source and results, with no conclusion about model pretraining or private corpora. The sealed, generated transport fixture checks address construction and media rejection without using live responses.

## Offline verification

Run the following commands from this directory. They require Python 3 and shasum. They make no network requests.

```sh
shasum -a 256 -c PUBLIC_PACKAGE.sha256
python3 -B fixture_heads_e313.py | cmp - generated-head-fixture-safe.json
python3 -B verify_head_stop_e313.py
```

`E313_PROSPECTIVE.sha256` retains the full pre-request commitment. The exact publisher-documentation control IDs remain owner-local. This package preserves the complete observed receipt and source for offline review. It contains no downloaded data or exact control routes. Repeating live acquisition is outside this replay.
