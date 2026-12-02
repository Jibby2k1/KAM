# E208 · G.17 five-digit industry addresses

**The archive capacity gate passed. Publisher taxonomy intake stopped before reading any workbook bytes.** A five-digit G.17 row has a different scope from the six-digit E206 design. The separate source gate does not change E206's result. [Locked protocol](PROTOCOL_E208.md) · [Verified source status](verified-source-status.json)

| Stable exact five-digit G.17 source | Development | Held |
| --- | ---: | ---: |
| Eligible industry IP rows | 26 | 16 |
| Three-digit families | 10 | 7 |
| Prespecified requirements | 16 rows and 6 families | 16 rows and 6 families |

Two parsers independently found all 42 stable code/title rows from 17 families. The split kept 64 exact measured and 23 E206 metadata-only earlier code/title reservations, with all old family roles retained. The planned alias label projects an authored Census activity's entire six-digit owner set through the exact official 2017 hierarchy. A match would attest membership in a defined industry branch. An absent branch would describe absence of an exact published five-digit address in the defined bank, with any partial or descendant scope separately flagged. No supported, ambiguous, or absent cue count was measured. [Fed classification timeline](https://www.federalreserve.gov/releases/g17/g17_revision_series.htm) · [2017 NAICS manual](https://www.census.gov/naics/reference_files_tools/2017_NAICS_Manual.pdf)

## Transport record

Two official Census HEAD requests left the structure workbook without an admissible length/encoding receipt. A locked method then permitted bounded streaming. Its first index GET omitted Content-Length and stopped before reading a body. One narrowly authorized reattempt returned the admitted size of 509,235 bytes, but the index Last-Modified validator differed by 48 seconds. The server returned HTTP 200 with XLSX MIME and no ETag in both index GETs. Identity remained unresolved, so the reader stopped. It never issued a structure GET. The four requests consumed zero workbook body bytes. No industry observations, held evaluation, prompts or model results were accessed. [HEAD receipt](private-input/headers.json) · [First GET stop](private-input/streamed-intake.json) · [Reattempt stop](private-input/streamed-intake-v2.json)

The 2017 manual publishes the complete ordered hierarchy and alphabetic activity index as a separate named official artifact. A future transport design could use that single public reference, require its own artifact pin and compatible type/size, and reconcile independently extracted counts and owner groups against the manual's printed structures before examining cues. This would need a separate bounded acquisition protocol. The two workbook routes remain stopped.

## Offline verification

The exact earlier archive caches are needed for independent source-code replay. The package contains aggregate and transport receipts. It contains no saved taxonomy or economic rows or exact industry identifiers. The network scripts are preserved to document the executed requests. Run the offline commands to replay the result.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B inspect_five_digit_archive.py --e187 "$E187" --e194 "$E194" --e206 "$E206" --output replay-gate.json
cmp replay-gate.json gate-a.json
python3 -B verify_transport_stop.py --root . --e187 "$E187" | cmp - verified-source-status.json
```
