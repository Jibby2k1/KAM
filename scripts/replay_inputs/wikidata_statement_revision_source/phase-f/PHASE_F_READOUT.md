# E317 Phase F Census roster readout

The named official Census ZIP answered HTTP 200 to one HEAD and one GET. The GET delivered 1,206,088 bytes. The runner accepted ZIP integrity, the exact member name, strict UTF-8 decoding and the frozen header. It then stopped during the projected identity-row check. The recorded failure code is `gazetteer_identity_row_invalid`.

Phase F therefore admitted no roster and left the second GET unused under the frozen source-mismatch stop rule. The ZIP response was discarded after the failed validation. The receipt cannot distinguish which of the combined row predicates rejected the source. No population values or Wikidata records were requested or opened. Local preflight authenticated the E102, E103 and E106 prior identity manifests using their frozen receipt and protocol digests.

The attached receipt records request counts, status, response byte lengths and commitments. It contains no Census names or identifiers, records from the source payload, QIDs or cohort membership.

## Verify the package

```sh
shasum -a 256 -c SHA256SUMS
python3 -B fixture_e317.py | cmp - generated-geometry-safe.json
python3 -B fixture_phase_f_e317.py
python3 -B verify_stop_e317.py
```

These checks use local files and generated fixtures. The named Census file is the sole Phase F network endpoint. [2020 Gazetteer authority](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.2020.html)
