# E247 prospective transport handoff

Verify `E247_STAGE.sha256` and `PRE_METADATA_E247.sha256` before acquisition. The frozen stage has no HTTP entry point. It includes exact URL generators, independent local receipt tests, an identity sealer and offline source adjudication. Any authorized collector should use the sequential envelopes below. Only the official registry responses described here enter the oracle.

| Phase | Exact requests | Scope |
| --- | --- | --- |
| Identity census | `oracle_e247.identity_queue()` | Eight category first pages. Retain only canonical project identity and declared GitHub repo. |
| Current owners | `owner_url(name)` for every candidate accepted by `nominated_census()` | At most 64 owner requests. Keep registry identity keys and GitHub alias only. |
| Histories | `api_url` and `index_url` emitted by `freeze_roster()` | Two rounds, sealed distinct source identities and no other paths. |
| Final owners | `owner_recheck_url` emitted by `freeze_roster()` | Exactly one per registered representative after both complete rounds. |

Pass census and owner payloads as in-memory UTF-8 bytes to `freeze_roster()` under the locked code. Count-only log the exclusions and component capacity. Store the full returned roster privately and use `replay_e247.commit(roster)` to seal it, alongside the original body digests. Stop immediately for `identity-floor-stop`. Derive histories exclusively from that frozen roster in label-independent sorted package order. Save each round under distinct private directories. If using split invocations, retain total acquired body bytes, attempts, retries and on-clock duration in an append-only ledger, carry over the full budget, and require both history rounds and owner recheck within one bounded transport session.

Record at minimum request ordinal, HTTP attempt timestamp, phase, requested host/path, final status, content type and encoding, optional Content-Length, ETag, Last-Modified, Retry-After, actual bytes counted, verified content SHA, and completion/failure reason. Bind exactly one successful sealed byte response per expected request; retain failed attempts' consumed bytes in accounting. API JSON accepts `application/json`. Sparse responses may arrive as NDJSON, JSON, plain text or octet stream, with complete newline NDJSON framing mandatory. Never follow a URL from a body or HTTP redirect. Use TLS verification and direct official hosts, no credentialed or proxy endpoint. A 404/410/451, unavailable entry or access failure has a source/transport reason. It supplies no absence observation.

After reopening each private payload and independently checking its byte count and digest, pass `reflect()` the locked roster, exact two complete rounds per package as `((api_a, sparse_a), (api_b, sparse_b))`, and the final owner bodies. Do not invoke the oracle on a partial capture and do not try substitute names, pages, bodies or dates. Exact agreement of typed releases from two capture rounds can hold when irrelevant response-envelope fields change. One crate can qualify as stable in one window and changed in another. A later experiment must group both with its same source component.

Reproduce the generated checks without opening any captured files.

```sh
sha256sum -c E247_STAGE.sha256
sha256sum -c PRE_METADATA_E247.sha256
python3.11 -B fixture_e247.py
```

This folder is a staged feasibility protocol. It has no registry census, selected private roster, release bodies, source qualification claim, prompts, model scores, or artifact download.
