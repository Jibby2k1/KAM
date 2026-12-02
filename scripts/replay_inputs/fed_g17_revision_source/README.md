# E187 Federal Reserve G.17 first-revision source qualification

**The archive and measurement gates passed. The registered same-age class gate failed.** All 96 detailed industry–month components had exact published observations at the first, second and third issue. Continued changes dominated the recorded four-decimal levels. No model inference was run. [Native aggregate](native-validation-v3/source-validation.json) · [Independent replay](independent-native-v1.json)

| Registered whole-component disposition | Development | Held |
| --- | ---: | ---: |
| Stable across all three issues | 0 | 3 |
| Changed at second issue and unchanged at third | 0 | 2 |
| Continued changing through third issue | 48 | 43 |
| Missing, delayed first change, or reversal | 0 | 0 |
| Registered minimum in each of stable and confirmed-revised | 16 | 16 |

The three held stable cases came from one industry across three boundaries. The two held confirmed-revised cases came from one industry across two boundaries. The result describes editorial stabilization over a fixed finite number of issue positions. It does not measure long-run stability, natural key retrieval, neural position behavior, or trained performance.

## What the source establishes

All ten Fed archive catalogs explicitly identified their latest reference month and original date. Archive dates agree with the historical calendar. The Fed declares 09:15 Eastern for each monthly release. During these windows that is 13:15 UTC. The broad data file HEAD responses carried distinct strong ETags, exact lengths and `Last-Modified` timestamps 11–20 seconds after the declared clock. Server timestamps are separate metadata. They do not assert an independently observed historical first-access time. The methodology describes the preliminary issue and a six-month estimation period. The two first-issue headings explicitly showed April preliminary, earlier month revisions, and seasonally adjusted 2017=100 industrial production on their original release pages. [Fed dated archive](https://www.federalreserve.gov/releases/g17/default.htm) · [Historical calendar](https://www.federalreserve.gov/releases/g17/release_dates.htm) · [Methods and timing](https://www.federalreserve.gov/releases/g17/Meth/MethIP.htm)

The ten dated schema files agree on 74 exact four-digit NAICS/IP code/title triples from 21 three-digit parents. Historical benchmark-weight columns in those documentation files were excluded from the roster logic. A fixed neutral hash partition chose 16 series per phase from 10 development and five held parents with zero shared parents. The exact source retains what the archived document labels as the industry identifier. The SA text file uses this bare code inside quoted records. Its dated publisher catalog identifies the content as seasonally adjusted. Two independent native readers confirmed all 32 selected codes and descriptors across all ten editions, exact four-decimal monthly records, and each issue's latest native month. [Preexecution metadata receipt](locked-metadata-v1/preexecution-metadata-seal.json) · [Narrow SA archive pins](narrow-native-intake-v1/native-intake-seal.json) · [Fed file format](https://www.federalreserve.gov/releases/g17/data_format.htm)

The first metadata gate used 40 calls and 2,681,854 metadata bytes. The narrower native intake added exactly 18 metadata requests and 699,500 bytes, including all remaining issue HEAD pins. Its SA objects totaled 26,495,050 bytes, 71.75% below the broader `alltables.txt` objects. Exactly ten SA files and two first-issue heading files were transferred once each within the 28.5 MB body budget. At 26,723,989 bytes total, all body lengths and hashes replayed. No observation columns from the two heading documents were extracted. The native readers used those two locked base/season headings, the actual narrow SA route, and original months and exact decimal values. [Native protocol](NATIVE_PROTOCOL.md)

The first attempt stopped before opening any SA files because the original heading selector did not cover the publisher's separate seasonality span. The second attempt stopped on the first SA file before class scoring because its documented industry code was serialized as a bare archive identifier. The repaired parser authenticated the prior bytes and reused them, with no refetches, roster changes or decision changes. The package preserves both earlier stop receipts and exact sources. The final extracted classes were independently reproduced by integer arithmetic at the publisher’s fixed four-decimal scale. [Attempt 1](native-validation-v1/source-validation.json) · [Attempt 2](native-validation-v2/source-validation.json) · [Final attempt](native-validation-v3/source-validation.json)

## Replay

```bash
shasum -a 256 -c SHA256SUMS
python3.11 -B validate_native.py --fixture
python3.11 -B independent_replay.py --archive "$E187_PRIVATE_ARCHIVE" | cmp - independent-native-v1.json
```

This artifact carries source code, exact metadata and aggregate receipts. The private archive contains the fetched publisher bodies at their original attempt paths. No per-component value or raw source data is included here.
