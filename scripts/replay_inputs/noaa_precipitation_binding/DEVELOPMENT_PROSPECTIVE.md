# Western 2025 NOAA source capacity

This extends the original 20-station source scout using western 2025
precipitation measurements. All original station IDs and their aliases are
reserved. The stage has no independent-role acquisition or model-facing
contexts. The purpose is to establish source capacity after the geography,
time, quality and filler controls have all been applied.

## Prospect and read limits

Use nine western geographic blocks from the locked latitude and longitude
edges. For each block, read a single metadata page of 80 western
precipitation catalog results. Use NOAA's station registry to bind coordinates,
station ID and names. A station must be a mainland WBAN or COOP site and have
a publisher PRCP coverage interval encompassing 2025 with at least 60%
catalog-reported long-run coverage. The coverage screen concerns data
availability. The roster builder cannot see precipitation values.

Choose up to eight complete stations per block in a deterministic hash order.
Exclude original pilot IDs, sites within 75 km of a pilot station, and exact
normalized aliases of pilot facility names. Apply the same site separation
and alias rule across the entire new roster. Alternate the strictly
metadata-ordered stations between the diagnostic and filler lanes within
each block. Pin the metadata response hashes, the ordered station roster
commitment and the assignment counts before reading any new measurements.
Leave unused slots empty and use the fixed 72-station maximum.

Request only the roster IDs, 2025, daily PRCP, metric units and the published
flags. Use batches of at most four and up to three parallel readers, with
128 KiB allowed per data response and 2.25 MiB of cumulative data at the
maximum roster. Never fetch full-station histories or yearly value archives.
Validate station membership and exact day bounds before decoding each
amount. Stop if the source responds outside the requested scope, if any
transfer exceeds a bound, or if the locked roster cannot be reproduced.
[NOAA Search Service](https://www.ncei.noaa.gov/access/search/documentation/search-service/)
[NOAA Data Service](https://www.ncei.noaa.gov/access/search/documentation/data-service/)

## Eligibility and decisions

Use metric millimeters converted exactly to native tenths of a millimeter,
measurement and quality flags unset, and source codes W, 1 or 7. Require
explicit zero or at least 1.0 mm and a minimum of 120 such endpoints per
station. For a 2×2 context, require two stations in the same block and lane,
two dates at least fourteen days apart, and the same source code in all four
cells. Each station and calendar date may appear only once across both
lanes. Select no more than two contexts per lane and block.

Select the filler contexts first from all defined native grids by fixed
hash order and reserve their dates. The filler selector chooses context coordinates
independently of the four-label pattern once the four endpoints are
defined. Keep every selected filler context and count the naturally
noncheckerboard subset. Select the diagnostic checkerboards second. Across
each diagnostic quartet, independently maximizing a station-only or
date-only classifier must give exactly two correct of four.

The stage passes development source capacity only if there are at least ten
checkerboard contexts and ten natural noncheckerboard fillers, with each
class spanning at least four geographic blocks. Earlier failure to
reproduce the metadata receipt, scope failure or insufficient qualifying
capacity is reported as a source stop. Export only aggregate counts and
raw-payload hash commitments, with no station/date data rows, result
assignments, values or model inputs.
