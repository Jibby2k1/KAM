# E213 · Official Census NAICS manual source stop

The single official PDF passed the predeclared HEAD size and type check. Its independently requested GET returned a different Last-Modified validator, so the verifier stopped before reading any PDF bytes. The route was not retried. [Transport receipt](private-source/transport.json) · [Offline verification](verified-stop.json)

| Transport check | Result |
| --- | --- |
| Official HEAD size | 7,693,624 bytes |
| Registered byte cap | 12 MiB |
| Exact MIME | `application/pdf` in both responses |
| Strong ETag | unavailable in both responses |
| Last-Modified difference | 13 seconds |
| HEAD / GET | 1 / 1 |
| Workbook or PDF bytes acquired | 0 |

This is an identity-admission failure under the registered protocol. The header discrepancy does not establish different file contents. No internal edition, title, index association, or whole-owner relationship was extracted by this acquisition. The official manual's documented complete structure and alphabetic index motivated the design. Its 2017 code scope and page map were registered before attempting transport. [Prospective protocol](PROTOCOL_E213.md) · [Official U.S. NAICS manual](https://www.census.gov/naics/reference_files_tools/2017_NAICS_Manual.pdf)

E208's 26 development and 16 held five-digit row reservations remain unchanged. Its two original workbook routes remain stopped. No supported, ambiguous or absent source label, Federal Reserve value, held outcome, prompt or model score was generated.

## Offline replay

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_stop.py --root . --e208 "$E208" | cmp - verified-stop.json
```

`$E208` is the complete local source qualification cache with the original owner-only bank commitment. This package contains no source rows and performs no network requests during the offline replay.
