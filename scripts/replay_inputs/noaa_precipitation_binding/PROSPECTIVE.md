# NOAA precipitation as a natural two-factor binding test

NOAA observes daily precipitation at named stations and publishes each
observation with an exact station ID, date, tenths-of-a-millimeter amount,
measurement flag, quality flag, and source flag. A measured zero and an amount
of at least 1.0 mm give two unambiguous endpoints. The source design uses the
two stations and two dates as independent query factors. Within a qualifying
checkerboard each station and each date separately has one observation at each
endpoint. Both isolated factors therefore give exactly 50% accuracy regardless
of the classifier. The adaptation of source records into questions belongs to
this study. The source measurements are NOAA observations. [NCEI record format](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)

## Source-only pilot

Use the original 20 domestic station histories reserved by the feasibility
scout. Decode 2025 only. Admit explicit zero with unset measurement and quality
flags, or at least 10 tenths of a millimeter under the same requirements.
Exclude trace, presumed zero, missing, invalid, low-positive, and flagged
observations from defined endpoints. Require all four observations in each grid
to carry the same recognized source code. The two station facility families
must differ. The dates must be at least 14 days apart. Group station facilities
by connected proximity within 75 km before reading observations. A chosen
context consumes both facility families and both exact dates in its lane.

Treat all 20 pilot station families as reserved. Match each station file
against the NOAA registry and capture SHA-256 of every complete response.
The source is a revisable NOAA release. A later change in bytes constitutes
a different release of this audit even if the selected daily entries survive.
Pin the recorded release and source digests for a frozen replay. Fetch only the
exact pilot station URLs, one official static registry, the official format
documentation and the release description, with explicit byte bounds and at
most three workers. Keep raw records, assignments and matrices in memory and
publish only aggregate counts and hashes.

The executable distinguishes the predesign census of qualifying grids from
two prospective source lanes. Assign facility families before reading values.
The filler lane selects the first
hash-ordered eligible complete grid in each admitted facility pair independently
of the four values' label pattern. Retain all observed patterns and report the
number of naturally occurring noncheckerboard contexts. Freeze these dates
before selecting checkerboards for the diagnostic lane. The diagnostic lane
uses checkerboards only for hidden scoring. Neither lane exports a row, tape,
answer label or assignment. The independent role remains unopened by this
program.

## Future independent role

Before any expanded acquisition, preserve disjoint geography and time. Reserve
mainland longitudes at or west of −94° and observations from 2025 for
development. Use mainland longitudes from −84° through −66° and observations
from March through October 2026 for the independent role. Keep the geographic
buffer and exclude the local facility families of all 20 scout stations from
each future role. Put a family wholly in one role and use each chosen family
at most once, including shams and fillers. Confirm each held station-day
amount against the separately parsed NCEI daily-summaries station CSV with the
same documented units and flags. A common publisher cross-check tests parsing
and joins independently of the `.dly` decoder. Freeze the source list, budgets,
finite sampling seed, context size, alternate evidence exclusions, minimum
detectable effect and stop rules before any held read. No expanded or held
acquisition is included in this package.

Present the same source context and exactly the same two candidate evidence
packets for all four queries in a quartet, with native distractor records
from other station/date combinations. Use opaque per-context station and date
aliases with equal token budgets. Independently mirror station aliases, date
aliases, question cue order, evidence-record order and output option order.
Mix contexts from prospectively assigned filler families in the same prompt
format and deliver each query separately with no quartet or filler indicator.
Keep scoring quartets and their labels in the evaluator, never in the
reader's context or model-facing metadata. The two endpoints, `recorded zero`
and `at least 1.0 mm`, remain fixed. Accept only layouts where the target
station/date is uniquely identifiable and count both option orders strictly.

For evidence necessity, first hide all four target outcomes when selector
structure could reveal an omitted outcome from another observed cell. Rescue
one with its exact verified observation while keeping all other lines equal.
A sham restores a similarly worded and positioned observation with equivalent
length and label content from another station/date. Measure strict quartet
retrieval and the evidence rescue versus sham per context. The classifier
can exploit an already nonadditive natural encoder, so report its held
query parallelogram contrast before relating the result to the affine bound
for an additive representation and two fixed keys.

[NOAA dataset citation and use constraints](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C00861)
