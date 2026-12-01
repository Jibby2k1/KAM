# USGS origin-revision source audit

The USGS ANSS Comprehensive Earthquake Catalog (ComCat) exposes versioned earthquake origin estimates through a public API. An origin version has a source, product type, source-assigned code and creation timestamp. The event-detail endpoint accepts `includesuperseded=true` for one event ID and can return older and deleted versions. The retrospective lane uses USGS-origin products with source `us`; current event aliases and overlapping product keys are grouped into a common family. Published creator and network fields remain provenance. Under USGS attribution guidance, credit the U.S. Geological Survey for USGS-produced information and separately check any third-party rights before redistribution. [USGS ComCat products](https://earthquake.usgs.gov/data/comcat/products.php), [FDSN Event Web Service](https://earthquake.usgs.gov/fdsnws/event/1/), [USGS attribution guidance](https://www.usgs.gov/information-policies-and-instructions/acknowledging-or-crediting-usgs)

## Publication clock

Each origin version can give an estimated physical origin time and a separately recorded product creation time. The detail format documents attachment modification times and an event-level update time. The public schema and this capture did not verify a historical first-public-visibility timestamp for individual versions. The old PDL tracker is no longer centrally supported. Capture HTTP times date this audit. They give no historical dissemination date for the versions already in the response. The audit can evaluate what the endpoint returns retrospectively in creation order. An as-of published-answer benchmark requires a dated public snapshot or a publisher-backed history of public visibility. [GeoJSON detail schema](https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson_detail.php), [PDL versioning](https://usgs.github.io/pdl/indexer.html), [PDL tracker status](https://usgs.github.io/pdl/userguide/tracking.html)

## Bounded source results

This was a small metadata-only feasibility sample, selected by fixed time windows, rectangular geographic bounds, source, magnitude floor and earliest event time. The first capture stopped before discovery when the known sentinel's superseded response exceeded the fixed byte limit. The separately recorded cap repair kept the same sentinel, roster logic and 5.5 MB overall ceiling. It returned one current and five exact same-key origin versions, including four earlier versions. The repaired capture used 2,125,032 response-body bytes over 19 requests. Linked attachments and reports were never requested. The shared response bodies were discarded after allowlisted origin metadata projection.

| Block | Discovered | Details read | Family components | Changed-magnitude families | Stable-magnitude families | Maximum disjoint matched pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alaska, November 2024 | 1 | 1 | 1 | 0 | 1 | 0 |
| California and Nevada, April 2025 | 4 | 1 | 1 | 0 | 1 | 0 |
| Japan, August 2025 | 4 | 4 | 4 | 1 | 4 | 0 |
| Andes, February 2026 | 4 | 4 | 3 | 1 | 3 | 1 |
| Total | 13 | 10 | 9 | 2 | 9 | 1 |

The 10 parsed event histories gave 31 exact origin versions with 21 adjacent same-key active pairs. Two changed their exact typed magnitude and 19 kept it stable. Eleven pairs changed at least one of latitude, longitude, depth or estimated event time. Stable magnitude controls retain the same magnitude scale and review class and may change other fields. Candidate matched controls also share the later-version creation-delay bin and are drawn from a different coalesced family in the same block. One close time–location neighbor reduced the family count. This heuristic groups likely dependent observations and leaves larger-scale seismic dependencies possible.

All 31 retained version rows reported nonzero magnitude, horizontal and vertical uncertainty fields. Measured from the version's own estimated origin, four product creation delays were below one hour, three were one hour to below one day, eleven were one day to below 30 days and thirteen were at least 30 days. These delays describe modelled estimates and later processing. They have no direct interpretation as dissemination delays, and a numeric revision indicates an archive difference rather than physical change.

The source had one matched block under the fixed rules. The three incomplete details all came from California and Nevada. Even if that block supplied a compatible match, two blocks would qualify, below the registered three-block threshold. Historical first public visibility was verified in zero blocks. The frozen public-as-of qualification stopped before creating query or model evaluation examples. The sample does not estimate ComCat-wide revision prevalence.

## Replay

Use Python 3.10 or newer. Run `python3 -B verify_public.py` from this directory to check the archived acquisition and analysis pins and the stop decisions. The observed result is in `results/general_benchmarks_evidence_loss/ld12-usgs-origin-revision-source.json` relative to the repository root. It releases counts and response commitments, with the original transport stop archived separately. The live catalog can add or change content. A new fetch is a new source capture and may yield different commits or counts.

```sh
python3 -B capture_repair.py /path/to/new/usgs-capture
python3 -B analyze_pilot.py /path/to/new/usgs-capture/source-private.json /path/to/new/usgs-aggregate.json
```

The analyzer also checks a generated exact-decimal and family-disjoint matching fixture. The typed acquisition projection stays in the replay output directory and is omitted from the public package.

## Different official-source candidate

A next feasibility candidate is corporate SEC Form 13F holdings reports and explicit restatements. Compare a public original `13F-HR` with a public `13F-HR/A` classified as a restatement for the same filer and report quarter. Separate amendments that add newly disclosed holdings. Candidate typed values include table-entry count and holdings amount for a verified unique holding key. Identify versions by accession and group by corporate filer family. Test exact changed roles and stable roles across full restatements, with independent quarter and corporate families. [SEC 13F data sets](https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets), [SEC Form 13F guidance](https://www.sec.gov/rules-regulations/staff-guidance/frequently-asked-questions-about-form-13f)

EDGAR archive and submissions metadata have accession numbers, reported periods and accepted time. The SEC documents a variable lag from acceptance to website availability. Preflight publisher daily public dissemination archive membership before evaluating any day-level public-as-of constraint. Use only documented public-day bounds or an authentic contemporaneous capture. A filing-first-publication time at finer resolution needs separate evidence. A bounded metadata census should precede any holding-table acquisition or evaluation. No SEC archives were sampled in this study. [SEC EDGAR access and fair access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data), [SEC publication-lag FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions)
