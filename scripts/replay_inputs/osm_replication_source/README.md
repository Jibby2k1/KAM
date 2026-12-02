# OpenStreetMap replication archive metadata

The original study froze four historical windows of 16 minutely states each to test whether archived map changes can supply adjacent genuine revisions. All four windows qualified on the documented OpenStreetMap Foundation archive. Both independent parsers accepted all 65 state responses, including one latest-state check. All 64 registered diff objects reported exact positive sizes. Together their headers describe 4,525,149 encoded bytes. The run read zero diff bodies. It establishes metadata availability and leaves the supply of matched revision pairs and historical first-public clocks unmeasured. [OpenStreetMap Foundation operations minutes](https://osmfoundation.org/wiki/Operations/Minutes/2023-10-19)

| Check | Result | Safe receipt |
| --- | --- | --- |
| E344 · Original endpoint | First state GET returned 302. The registered method stopped without following the redirect or reading a body. | [Original stop](independent_temporal_source_e344/owner-phase-a-v1/aggregate.safe.json) |
| E347 · Redirect address | One separate HEAD returned 302 and advertised the exact destination documented by the foundation. The observed Location was classified without exporting its value. | [Header-only check](osm_archive_redirect_e347/owner-head-v1.safe.json) |
| E348 · Direct archive | 129 successful requests covered one latest state, 64 numbered states and 64 length-only HEADs. There were no redirects or retries. | [Direct archive receipt](osm_direct_archive_metadata_e348/owner-direct-archive-v1/aggregate.safe.json) |

The second check certifies the address advertised by that HEAD. The third measured the documented archive directly. The original stop remains part of the provenance. Windows A and B are the commissioning role. C and D are the source-feasibility replication role. The metadata census ranges from 531,219 to 1,642,551 encoded bytes per window.

Replay offline with Python 3.11. Run fixture_metadata_e344.py, fixture_e347.py and fixture_e348.py from their corresponding directories. Each stage includes its own source hashes. The safe receipts commit to the exact ordered private metadata independently of any later parser, label or evaluation choice. [E344 protocol](independent_temporal_source_e344/PROSPECTIVE_E344.md) · [E347 protocol](osm_archive_redirect_e347/PROSPECTIVE_E347.md) · [E348 protocol](osm_direct_archive_metadata_e348/PROSPECTIVE_E348.md)
