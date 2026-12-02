# OpenStreetMap revision source capacity

All 64 registered OpenStreetMap minutely diff objects returned HTTP 200, matched their prior exact lengths, and passed gzip integrity and two independently implemented XML parsers. The capture covered 4,525,149 compressed bytes, 47,856,298 decoded bytes and **170,494 node-version rows** across the four predeclared windows. The independent source decision is **zero eligible changed-and-stable matches**. [Bounded metadata study](../osm_replication_source/README.md) · [Exact result](aggregate.safe.json)

| Registered measurement | Result |
| --- | ---: |
| Create, modify, delete observations | 135,199 / 23,307 / 11,988 |
| Typed nodes with a qualifying amenity locator | 40 |
| Dependence families among candidate nodes | 5 |
| Candidate family edges after native eligibility and control matching | 0 |
| Maximum disjoint changed-and-stable pairs | 0 |

An eligible pair requires two adjacent revisions within one window, matching identity tags and the original coordinate/change or stable-control conditions. A matched pair of pairs also needs the same amenity class and sequence-gap bin and disjoint families. No candidate edge met all requirements. The conclusion covers these four short windows and five amenity classes. No prompts, generated model inputs or benchmark scores were produced.

The capture preserved archive state and edit clocks as separate fields. The original time an edit first became publicly visible remains unknown. The 14 offline suites exercise bounded transport and parser agreement, then verify the maximum family matching against independent exhaustive search on 144 generated graphs. Both parsers discard attribution metadata from the internal typed projection. The source remains © OpenStreetMap contributors. [Source policy](https://www.openstreetmap.org/copyright) · [Exact protocol](PROSPECTIVE_E351.md)
