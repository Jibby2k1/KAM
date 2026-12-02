# E317 Phase F offline recovery design

The v1 response passed exact ZIP, ZIP integrity, single-member and strict UTF-8 checks, and its header matched. The failing row had the expected field count. The v1 code collapsed five predicates into one error: two uppercase ASCII USPS letters, a seven-digit GEOID, a nonempty name after the registered trailing trim, a two-decimal LSAD and absence of a repeated GEOID. V1 discarded the downloaded bytes and recorded neither a first-body digest nor the failing predicate. The exact cause cannot be identified from local evidence.

The frozen source references name the 2020 national Places Gazetteer, its layout and legal-area code references. The local custody search found the frozen design and request receipt but no saved Census member or copy of the publisher's vintage layout/code table. An official noncohort LSAD serialized as a single digit or containing letters would hit the numeric-only v1 predicate even if its row were structurally valid. These are plausible classes to diagnose. The synthetic tokens exercise the logic and make no claim about which legal tokens the Census file contains. A structurally valid row outside the state stripes, including Puerto Rico or the District of Columbia, already passes v1 if its USPS, GEOID, name and LSAD match the original syntax and its GEOID is unique. An ordinary numeric CDP or balance code also already passes identity validation. Those categories therefore do not explain the v1 stop on their own.

## Fixed rules

| Case | Recovery handling |
| --- | --- |
| Exact ZIP member, strict UTF-8/BOM, registered header and field count | Keep each gate. Parse physical LF, CRLF or CR record boundaries. An embedded Unicode separator remains a label character. Only the frozen trailing formal-field trim is applied. |
| Valid Places row in a district, territory, island area or other USPS outside the stripes | Count it in the national projection and outside-stripe aggregate. It never enters either name bank regardless of legal subtype. This rule does not claim particular island areas are present in the 2020 file. |
| Valid Places row with an unregistered numeric LSAD, such as a CDP | Preserve the original row in the national projection and exclude it before name normalization, cross-role reservations and ranking. A city-like printed suffix never overrides the literal LSAD. |
| Exact, separately published Places LSAD exception with a different form | A future separately sealed contract may explicitly list an exact source-vintage token with authoritative provenance and allow it in the national projection only. The admission allowlist is empty today. A general Census code list, syntax alone, a guessed alias or a string-to-number conversion supplies no authorization. |
| Malformed/ambiguous identity, empty name, unknown nondecimal LSAD, duplicate GEOID, or state/county/county-subdivision identifier shapes | Stop, with counts identifying each predicate triggered. Do not pad, remap, deduplicate or silently skip a row with a source error. Valid Places GEOIDs remain unique raw seven-digit strings across the complete file. |
| Eligible in-stripe 25/43/47 row with a mismatched city/town/village designator | Preserve the valid national projection row and keep its existing candidate exclusion. Normalize only candidate short names with the frozen NFKC, casefold, whitespace and legal-suffix rules. |

Preserve the original prior-exposure commitments, both geographic stripes, cross-role name reservation and component-level prior GEOID exclusions. Apply the unchanged hash ranking, six different-state homonym components plus four singleton components per stripe, 16+16 place addresses and one primary per component. The offline code calls no transport function and cannot admit a roster from a single ZIP.

## Telemetry and future wire scope

The parser counts structurally valid records, fatal rows and nonexclusive predicate failures without stopping at the first table error. It reports an aggregate row-type count under development, confirmation, outside-stripe scope or unresolved USPS syntax. Wrong-width rows have no identity predicates evaluated. The repeated-ID count is after the first structurally projectable occurrence of that seven-digit token, regardless of independent predicate failures on either row. Both the physical-tab parser and independent CSV extraction must produce identical ordered projections and telemetry. The fixed release allows body and member digests and lengths, aggregate counts and fixed status codes. It carries no row index, row example, exact token value, name, GEOID, candidate membership or per-row commitment.

If separately authorized, the minimal diagnostic is one ordinary full GET to the exact frozen ZIP URL and zero new HEAD requests. The prior HEAD already supplied HTTP 200 with a 1,206,088-byte representation length. Require that length within the unchanged 2 MiB compressed and 8 MiB decoded caps, HTTP 200 identity encoding and no range response. Retain the same descriptive user agent, serial request policy, 12-second timeout and redirect/retry prohibition. Commit the bounded payload digest and save the compressed bytes owner-only with mode 0600 before ZIP/table validation, so a source stop remains reproducible offline. Releasing the public-safe receipt does not transfer the ZIP. The original first-body digest is unavailable and a new GET cannot establish retrospective byte identity or admit a roster. Any further admission run requires its own prior review and the original two byte-identical acquisitions with independent schema and roster validation.

The v1 archive, original Phase F receipt and source design are unchanged. No native request was made for this recovery.

## Offline replay

```sh
shasum -a 256 -c SHA256SUMS
python3 -B fixture_recovery_e317.py
python3 -B v1-reference/verify_stop_e317.py
```

If a single exact ZIP later enters authorized owner-local custody, `python3 -B parse_recovery_e317.py OWNER_LOCAL_ZIP` emits aggregate diagnostics. It has no URL option or HTTP call. An unresolved token stays fatal pending specific source review.
