# NOAA precipitation binding source qualification

The [prospect](PROSPECTIVE.md) fixes the source, the two answer endpoints, the
facility and time rules, and the filler selection procedure. The live
qualification reads 2025 measurements from the 20 facilities reserved by the
original scout. Its standard output contains source commitments and aggregate
counts. The intended independent role uses separate facilities, geography and
dates.

The [predesign receipt](predesign.safe.json) binds the exact 20 station
histories and counts 6,403 usable daily observations. The census found 171
distinct-facility station pairs and 137,260 eligible station/date grids that
reuse sources. The locked split selected four checkerboard contexts and five
natural noncheckerboard filler contexts, using 18 distinct facility families
and 18 distinct dates. Either isolated factor can identify at most 8 of the 16
answers across the four checkerboards. The selected contexts establish
feasibility, and the independent role is unopened.

The native comparison design fixes the independent cue encodings and the
candidate interface before fitting. Lean verifies why a station-only or
date-only rule gives two correct cells out of four on each checkerboard and
why a single visible payload can undermine an evidence removal.
[Model comparison design](TRANSFER_DESIGN.md) · [Lean proof and worked example](../natural_checkerboard_lean/README.md)

The larger western 2025 capacity audit passed with 14 diagnostic contexts and 14 natural noncheckerboard fillers from 56 facilities and 56 dates. The independent role remains closed. [Western development result and source replay](DEVELOPMENT_RESULTS.md)

All 18 original value response packets also replay exactly offline against the pinned metadata and source receipts. The release tools keep the anonymous evidence and queries separate from the grading sheet. [Verified source release design](MATERIALIZATION.md) · [Frozen reader development protocol](READER_DEVELOPMENT.md)

The frozen native reader failed the development competence gate and selected the same letter under every option reversal. [Development reader results](READER_DEVELOPMENT_RESULTS.md)

```sh
shasum -a 256 -c PROSPECT.sha256
python3.11 -B fixture.py
python3.11 -B qualify.py --pilot --expected-station-receipt \
  76e24264df07e8506531aec7c809338ebe93a48685c8eff47014ef6ece15835d
```

NOAA revises its published histories. The last command requires byte-for-byte
identity with the source scout. To audit a different publisher revision,
record a new receipt with `--pilot` and keep its counts distinct.

[NOAA GHCN-Daily data and citation](https://doi.org/10.7289/V5D21VHZ) ·
[GHCN-Daily methods](https://doi.org/10.1175/JTECH-D-11-00103.1)
