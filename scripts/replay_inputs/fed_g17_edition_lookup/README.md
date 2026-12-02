# E194 G.17 first-revision retrieval with mature controls

The registered source and typed lookup feasibility gates passed. Both phases use authentic seasonally adjusted industrial production levels in 2017=100 units. Every candidate latest-month level changed between its first and second issue. Every same-month prior-year control held its exact published level across the same pair of issues. E187's separate same-age class gate remains failed. [Count-only aggregate](aggregate.json) · [Locked design](PROTOCOL.md)

| Endpoint | Development | Held |
| --- | ---: | ---: |
| First-to-second changes / current candidates | 48 / 48 | 48 / 48 |
| Unchanged / mature candidates | 48 / 48 | 48 / 48 |
| Distinct industry series in each class | 16 | 16 |
| Three-digit industry parents in each class | 9 | 8 |
| Distinct second-issue boundaries in each class | 3 | 3 |
| Exact native value plus latest source custody checks | 288 / 288 | 288 / 288 |

Two independent native readers agreed across 384 exact slots. No series code appeared in E187's selected roster or both E194 phases. Families remain disjoint across phases. For all 96 mature controls, the latest source edition advanced despite the identical published level. Eight authenticated archived editions and two unit attestations were reused offline. The first attempt's display-title gate stopped before classification. The corrected preflight required exact IP code and explicit four-digit NAICS, and compared the full publisher heading across each phase's four editions. That correction retained all panel rows, timestamps, slots and class thresholds. [First attempt](attempt-v1/source-stop-v1.json) · [Final lock summary](intake-safe-v2.json)

Class and age are perfectly confounded in this panel. The lookup must return the exact native value **and** source edition given the same address and a query time. The task qualifies as-of retrieval under the documented issue schedule. It gives no evidence of how to predict revision classes at fixed age. The declared issue clock uses the publisher timetable. Origin Last-Modified followed it by a recorded offset and is distinct from observed first access. [Federal Reserve historical release dates](https://www.federalreserve.gov/releases/g17/release_dates.htm) · [Federal Reserve archive](https://www.federalreserve.gov/releases/g17/default.htm)

## Offline replay

The archive argument points to the original owner-only E187 archive with the exact body and metadata paths named in its protocol. This package includes executable code, public aggregate receipts, and byte commitments. The replay builds both private gates in a fresh location. The checked package contains no natural rows, series identities, labels, body contents or model results.

```bash
shasum -a 256 -c SHA256SUMS
bash replay.sh "$E187_PRIVATE_ARCHIVE"
```
