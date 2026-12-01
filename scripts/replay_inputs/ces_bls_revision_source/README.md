# E184 BLS establishment employment vintage qualification

**The BLS source stayed closed at the metadata gate.** The publisher documents national non-seasonally adjusted three-digit CES vintage data and lists one archive for the industry CSV files. The previous request to that archive returned HTTP 403. This study made zero further requests to it. The separate XLSX links are for seasonally adjusted supersector data and a template. The publisher metadata reviewed here supplied no separately advertised same-type industry archive or verifiable member manifest. [BLS vintage documentation](https://www.bls.gov/web/empsit/cesvininfo.htm) · [Publisher download catalog](https://www.bls.gov/web/empsit/cesvindata.htm)

All eight direct requests to the allowlisted release, calendar, documentation and non-value metadata endpoints returned HTTP 403 with zero response data captured. Public metadata excerpts seen before these direct failures corroborated four of twelve planned clock entries and directly described the three-digit coding scheme. They show the June 2023 reference month scheduled July 7 at 08:30 Eastern, followed by August 4 and September 1 at the same hour. The 2025 excerpts show September 5 at 08:30 for the August reference month. The full dated chronology could not be bound. [2023 BLS calendar](https://www.bls.gov/schedule/2023/home.htm) · [2025 BLS calendar](https://www.bls.gov/schedule/2025/home.htm) · [Dated release index](https://www.bls.gov/bls/news-release/empsit.htm)

The public mapping describes exact NAICS 2022 codes separately from partial or combined codes. The available dictionary excerpts include six exact three-digit examples. Those examples document the type and disjoint grouping rule. They do not show availability in both historical vintages or qualify a symmetric 16-per-phase roster. No native files, vintages, benchmark rows or model outputs were opened. [BLS current classification](https://www.bls.gov/ces/naics/naics-2022.htm) · [Fixed-width metadata specification](https://download.bls.gov/pub/time.series/ce/ce.txt) · [Industry dictionary](https://download.bls.gov/pub/time.series/ce/ce.industry)

The independent Federal Reserve G.17 candidate has ten matching archive and historical calendar dates. The publisher declared 09:15 Eastern for each date, equivalent to 13:15 UTC on the proposed dates. A separate qualification would check the detailed historical codes and first provisional reference months before any observation access. [Federal Reserve candidate and exact dates](FED_G17_PROSPECTIVE.md)

## Reproduce the aggregate offline

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify.py | cmp - qualification.json
```

The immutable capture receipt contains route statuses and byte counts. The excerpt facts are independently transcribed published metadata. The verifier checks the registered limits, dates and timezone conversions. Acquisition source is included for provenance. The replay uses the existing receipts.
