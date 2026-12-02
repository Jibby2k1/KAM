# E317 Phase F single source diagnostic

This wrapper runs the immutable v2 offline diagnostic after one exact and separately approved Census HTTPS acquisition. It reauthenticates the old failed v1 receipt and source package, the complete v2 manifest, the v2 source package, and the already used v1 request budget. A fixed fresh `owner-run` directory reserves the only launch. There are no options for another directory, endpoint, request or retry. No Phase F roster or downstream lookup is authorized by this wrapper.

## Offline verification

```bash
shasum -a 256 -c SHA256SUMS
python3 -B fixture_transport_e317.py
```

The generated tests check the serialized origin-form GET using the standard library, hostname and certificate verification, and exclusion of ambient proxy routing. They exercise rejected statuses and headers, short or overlong payloads, cleanup and the exact unchanged v2 parser on two synthetic ZIPs at the required byte length. No test makes a native request.

## Single broker-reviewed native command

Run once after separate approval using the fixed directory and only this command. This handoff does not record that approval or execute the acquisition.

```bash
python3 -I -B /private/tmp/kam-dec01/wikidata_statement_revision_e317/phase-f-diagnostic-launch-v3/run_diagnostic_e317.py
```

The direct TLS client uses the frozen method, URL and descriptive headers. HTTP/1.1 supplies its Host field. The wrapper explicitly requests connection close so it can distinguish the exact encoded response length from bytes hidden by standard header-based clipping. It rejects redirects, non-200 statuses, range and transfer coding headers, missing or duplicate Content-Length, discarded encodings, truncation, and any extra byte. It observes at most 1,206,089 body bytes, writes at most 1,206,088, and uses the original 12-second whole-request limit. It never uses credentials, proxies, ambient request headers or Wikidata. A refusal or unsupported transport leaves the one-shot reservation intact.

A valid exact body is sealed with SHA-256 in `owner-run/transport-receipt.safe.json` before running the verified local parser. The complete ZIP stays in `owner-run/owner-only` at mode 0600, including when an original row predicate stops the diagnosis. The frozen original 2 MiB encoded and 8 MiB decoded ceilings still apply. The aggregate input and parser result must have the same body SHA, and only the finite registered count-and-digest schema is accepted. No ZIP, decoded member, ZIP log, source identifiers, per-row hashes, or row text belong in a transfer.

- `transport-stop.safe.json` records failure before the diagnostic and removes incomplete bytes.
- `diagnostic.safe.json` records the isolated v2 parser outcome with its exact transport seal. Success or source stop leaves roster release closed.
- `diagnostic-stop.safe.json` records failure of diagnostic execution or its output schema while retaining the sealed owner-only ZIP.

The older v1 response had no retained body checksum. A successful v3 GET can diagnose this newly sealed file without proving it is identical to the discarded v1 bytes or meeting the separate two-acquisition roster requirement.
