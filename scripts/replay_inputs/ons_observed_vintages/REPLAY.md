# Archived ONS two-clock payload retention

E165 uses 12 closed versions of official ONS MGDP data in two disjoint
reference windows, January–June 2024 and January–June 2026 vintage
blocks. The two representations agreed on 16,200 registered monthly series
cells across all 12 releases and on both in-file birth headers. The analysis
uses 216 release-month-series rows and publisher release timestamps. It
contains no GDP values, model outcomes, or HTTP first-arrival observations.
The four series share both cohorts' publisher and release schedules.

The safe package includes the frozen design and release metadata commitments,
24 public file URLs/digests, exact decimal table readers, an exact retention
comparator, a small global-subset enumerator, and a second binary-capacity
solver check. The two copies of every original archive source were read in
the comparison. The source commit is 9,885,439 native file bytes and 2,348,990
publisher metadata bytes, below the 35,000,000-byte cap.

- Run `python3.11 -B capacity.py` for a 729-history no-data fixture.
- In a writable copy, run `python3.11 -B replay.py` with Beautiful Soup 4
  available. It fetches the 24 pinned publisher files serially, checks each
  byte digest before parsing, and requires a byte-identical aggregate.
- For local source copies in `native-private/`, use `--offline`.
- Add `--independent` with SciPy and NumPy available to solve all 16 recorded
  capacity objectives and compare uniqueness with an independent optimization
  formulation. The original solver used SciPy 1.17.1. Run in a writable
  copy and keep `native-private/` outside publication.

The publication receipt pins the metadata observed at acquisition time.
Running `acquire.py metadata` separately in scratch from exact current ONS
URLs independently rechecks release metadata and records new page digests.
The live archive listing may accrue future releases and HTML publishing
changes. `replay.py` deliberately uses the committed metadata receipt and
exact closed-version objects for the historical replay.

Publisher wall time is recorded alongside UTC derived using Europe/London.
The dated bulletin and both archive headers independently verify each issue
date. The dated bulletin and the two table extents confirm each edition's
last reference month. The publisher's in-file and bulletin source
scope says these are one-decimal CVM SA index values. When the index
reference basis changes between blocks, each block remains a separate
typed panel. [ONS 2024 base-date bulletin](https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/april2024)
and [ONS 2026 GVA1 table](https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/april2026/pdf#page=26).

Source: Office for National Statistics licensed under the Open Government
Licence v.3.0. [ONS terms](https://www.ons.gov.uk/help/terms-conditions).
[Publisher’s preceding versions](https://www.ons.gov.uk/economy/grossdomesticproductgdp/datasets/gdpmonthlyestimateuktimeseriesdataset/current).
