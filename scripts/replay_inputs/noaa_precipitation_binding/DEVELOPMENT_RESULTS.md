# Western NOAA development source capacity

The western 2025 source passed the locked capacity gate. It yielded 14
checkerboard contexts across eight of the nine geographic blocks and 14
independently sampled natural noncheckerboard fillers across all nine. The
gate required at least ten of each across at least four blocks per lane.
The two lanes used 56 distinct facilities and 56 distinct calendar dates.
Station-only and date-only rules each had a maximum of 28 correct of the
56 diagnostic views. This controls exact facility and date reuse. Shared
regional weather systems may still correlate different dates and facilities.
[Aggregate capacity receipt](development_capacity.safe.json)

The metadata-only lock selected 72 new facilities after excluding the
original scout IDs, their nearby facilities and exact normalized metadata
aliases. The 18 batches of date-filtered NOAA responses contained 25,156
station-days. Of these, 20,878 had quality-clean measurements in the
registered native units with an allowed source code, and 19,838 met an exact
endpoint. Sixty-five facilities met the per-station endpoint minimum,
including 33 diagnostic and 32 filler facilities. The completed value
pass transferred 1,074,932 bytes. The original pilot, the independent
role and model evaluation remain separate from this development
qualification. [Fixed acquisition prospect](DEVELOPMENT_PROSPECTIVE.md) ·
[NOAA date-filtered Data Service](https://www.ncei.noaa.gov/access/search/documentation/data-service/)

The prospect was committed as `532edd7f79707b0915c614f18e914dfc53aed7fc`
before any development values were read. Live catalog drift changed the
hash of an early planned roster, and the two admission attempts stopped
before opening measurements. A further catalog timeout stopped before
the replacement roster was sealed. The final roster was selected by the
same prospective procedure, and its complete publisher metadata snapshot
was sealed before opening values. The first value attempt stopped on
unavailable or unrecognized measurement metadata. The completed replay
excluded those rows under the existing quality eligibility rule and
reused the exact same private snapshot and roster.
[Early transport stop](development_transport_stop.safe.json) ·
[Early roster drift stop](development_roster_drift_stop.safe.json) ·
[Metadata timeout](development_metadata_timeout.safe.json) ·
[Measurement format stop](development_attribute_format_stop.safe.json) ·
[Pre-value metadata lock](development_metadata_snapshot.safe.json)

The retained owner-only snapshot contains nine metadata catalog responses
and one station registry response. It reproduced the pre-value aggregate
receipt byte-for-byte. The following offline check requires that exact
snapshot directory. The public aggregate receipts commit to the metadata
and value response hashes.

```sh
shasum -a 256 -c DEVELOPMENT_PROSPECT.sha256
python3 -B fixture_development.py
python3 -B qualify_development.py --metadata \
  --replay-metadata-packets "$KAM_NOAA_METADATA_DIR" \
  | cmp development_metadata_snapshot.safe.json -
```
