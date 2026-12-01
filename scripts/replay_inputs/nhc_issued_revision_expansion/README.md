# Fresh NOAA NHC historical issuer-time revision qualification

The 2009–2020 expansion passed the frozen-reader source gate. Both development blocks supplied one independent pair. All eight held-out basin–years qualified, with 27 matched changed/stable pairs after dependence controls. The held-out requirements were six qualifying blocks and 24 pairs, with two to five credited per block. The fit reserve failed its separate requirement. Eastern North Pacific 2010 had seven eligible changed storms and zero stable controls. No supervised fit or model scoring was performed.

| Basin–year | Phase | Typed storms | Changed / stable | Conservative matched pairs |
| --- | --- | ---: | ---: | ---: |
| Atlantic 2009 | Fit reserve | 7 | 3 / 4 | 2 |
| Eastern North Pacific 2010 | Fit reserve | 7 | 7 / 0 | 0 |
| Atlantic 2011 | Development | 8 | 6 / 2 | 1 |
| Eastern North Pacific 2012 | Development | 8 | 7 / 1 | 1 |
| Atlantic 2013 | Held out | 14 | 8 / 6 | 5 |
| Eastern North Pacific 2014 | Held out | 13 | 9 / 4 | 2 |
| Atlantic 2015 | Held out | 12 | 9 / 3 | 3 |
| Eastern North Pacific 2016 | Held out | 14 | 8 / 6 | 4 |
| Atlantic 2017 | Held out | 13 | 10 / 3 | 2 |
| Eastern North Pacific 2018 | Held out | 14 | 8 / 6 | 3 |
| Atlantic 2019 | Held out | 12 | 5 / 7 | 5 |
| Eastern North Pacific 2020 | Held out | 13 | 5 / 8 | 3 |

The frozen selection used 12 fixed season indexes, 142 distinct storm indexes and 276 official forecast bulletins. Atlantic 2015 had only 12 distinct links in the publisher’s column. The fixed roster contained three storm indexes with conflicting displayed schedule metadata and one without a regular pair. No excluded storms were replaced. A metadata-only check for whether the discrepancies followed an already verified earliest pair returned identical plan bytes. The 11,750,244 body bytes stayed under the 16 MB cap, with three concurrent requests and no retries. All 276 planned bulletin fetches succeeded. The repaired pilot parsers were preserved, with the exact historical NHC office-name change from the agency’s service notice frozen before body requests. Both parsers agreed on the exact source identities, issuance times, target-valid UTC and winds of the 135 eligible storm pairs. Every sampled pilot year is excluded from these fresh data.

The target is a published wind forecast at a fixed valid UTC. Its older 24-hour and newer 12-hour revisions are issued 12 hours apart. The parser checks the date and issue time against the same archived product and index. It treats nominal cycle, printed issuer time, target-valid time and archive capture as different clocks. Historical first web arrival is unverified. Matching requires nonreuse of storm groups, content and issue dates. Conservative temporal coalescing removed one otherwise admissible match, in Eastern North Pacific 2014. A component- and day-constrained explicit matching check agreed with independent enumeration of all feasible subsets. Years and storms are separated across roles. All years still share an archive, an issuing organization and related forecasting systems.

## Replaying the count-only receipt

Use Python 3.11 and Beautiful Soup. `CAPTURE` points to the frozen private copy of the official publisher index files, bulletin files, and transport receipts. The exact publisher roots and scope are in `selection-lock.json`, and the stage payload hashes and counts are in `transport-summary.json`. A fresh live capture is a new source input.

```sh
python -B qualification.py --fixture
python -B metadata.py storm --work "$CAPTURE" --out fresh-storm-plan.json
python -B metadata.py advisory --work "$CAPTURE" --out fresh-advisory-plan.json
python -B qualification.py --work "$CAPTURE" --plan fresh-advisory-plan.json --out fresh-aggregate.json
cmp aggregate.json fresh-aggregate.json
python -B verify_public.py
```

Two runs with different Python hash seeds returned byte-identical source request plans and aggregate. Credit NOAA, National Weather Service, and National Hurricane Center for the original products. This package contains code, counts and commitments only.

- [NHC forecast and advisory archive](https://www.nhc.noaa.gov/data/)
- [NHC issue schedule and valid time](https://www.nhc.noaa.gov/verification/verify2.shtml)
- [NHC contemporaneous office-name change](https://www.nhc.noaa.gov/news/pns7_2010.shtml)
- [NWS source reuse terms](https://www.weather.gov/disclaimer)
