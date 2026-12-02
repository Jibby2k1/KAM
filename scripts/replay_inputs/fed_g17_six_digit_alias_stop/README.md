# E206 · G.17 six-digit industry alias source gate

The locked metadata gate stopped before acquiring a Census code list or activity index. The ten authenticated G.17 archive dictionaries share 23 exact six-digit NAICS/IP headings from 11 parent families. The registered split needed at least 32 distinct codes and 12 disjoint families across its two phases. This fails even before old study reservations or any language filter. [Locked protocol](PROTOCOL_METADATA_E206.md) · [Independent capacity check](independent-capacity.json)

| Metadata capacity | Development | Held |
| --- | ---: | ---: |
| Exact eligible G.17 IP rows | 8 | 15 |
| Three-digit families | 5 | 6 |
| Prespecified requirements | 16 rows and 6 families | 16 rows and 6 families |

The replay reserved all 64 earlier exact IP codes and normalized titles. Previous three-digit groups stayed in their original phase. Phase grouping, counts and the upper bound use G.17 headings and exact codes only. The official timeline confirms that both archived release windows use the 2017 industry classification. No Census alias, ambiguity or unknown class was scored. No production value body, held outcome, or model input was opened. [Gate receipt](gate-a.json) · [Fed classification revision record](https://www.federalreserve.gov/releases/g17/g17_revision_series.htm)

A future five-digit hierarchy study could test a different address level and require complete six-digit descendant membership from the official 2017 Census hierarchy. A separate source such as County Business Patterns documents publication at six-digit resolution. Either design would need its own candidate, ambiguity and bounded-absence checks. [Official NAICS hierarchy](https://www.census.gov/programs-surveys/economic-census/year/2022/guidance/understanding-naics.html) · [CBP methodology](https://www.census.gov/programs-surveys/cbp/technical-documentation/methodology.html)

## Replay

Use the exact prior owner-only E187 metadata cache and E194 reservation lock. The package includes no original heading/title records or study IDs.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B inspect_archive_metadata.py --e187 "$E187" --e194 "$E194" --output fresh-gate-a.json
cmp fresh-gate-a.json gate-a.json
python3 -B verify_capacity_independent.py --e187 "$E187" --gate fresh-gate-a.json | cmp - independent-capacity.json
```
