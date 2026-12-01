# E165. Archived ONS monthly GDP vintages

This source-only comparison measures exact retention of published typed values.
It uses the publisher's scheduled release time as the knowledge clock. It does
not measure the first HTTP arrival of any response. The semantic clock is the
reference month. Within a reference month, edition release time breaks ties.

Use closed MGDP versions 67–72 and 91–96, exactly as listed in
`design.json`. Each is identified by the next scheduled archive supersession
and the paired file's own release declaration. Use both native CSV and XLSX,
and take each dated GDP bulletin and dated GDP time-series release as
independent checks on the relevant publication. Schedule times printed on ONS
pages are UK wall clock; Europe/London yields UTC. Both clock forms are
preserved. No newly selected release, mutable latest file, or corrective
substitution is permitted. The same two blocks, reference range, and four
series IDs apply to all comparisons. Publisher weights/base years can differ
between blocks. No typed unit/title or basis switch is permitted within either
block. Each key is independent for storage but shares its cohort's publisher
and vintage dates.

Use the exact finite displayed decimal, not floating error tolerances or a
GDP revision threshold. Require same title and unit meaning, embedded release
date and same set of available monthly dates and chosen values on both formats.
If XLSX omits the source release date, use the complete three-way date link
from ONS time-series release, dated bulletin and matching CSV, recording the
XLSX omission. Reject explicit inconsistent dates in either format. The full
latest reference month must be exactly the independently frozen reference
period for that vintage, with no within-window hole or displacement. The
initial observed values are only baselines as of the first selected release.
Later observed changes at the same reference month are revisions, while the
first appearance of a new reference month is introduction. Unobserved cells
before that introduction do not become written zeroes or retractions. Stop
on missing or mixed-provenance rows, malformed exact values, semantic or
chronology failure, or 35,000,000 bytes across acquisition. Row-level or
inferred monetary/economic results are outside this task.

One row per present edition-month-series is retained in the exact source
history even if its numeric payload matches its predecessor. For each series
and block, order these original rows by (month, release) and consider
knowledge cutoffs just before the baseline and at each distinct release.
Latest eligible original at or before the selected semantic cutoff yields
its exact payload, or None. Compare:

1. One-clock adjacent payload run starts in the fully known row order.
2. The unique smallest E037 subset exact at each original semantic row
   prefix and knowledge cutoff, computed by presence-aware prefix changes.
3. The smallest original subset exact only over whole-month cutoffs. Choose
   per-month subset by exact exhaustive masks sorted by size and lexical index.
   Because earlier month's output vector must already be preserved, search
   decomposes by month. Report ambiguity of a minimum separately. Include
   the pre-first-month None query in the exhaustive replay.

Each required E037 row must have a necessity witness. Verify retention and
None equality with a second direct eligible-row oracle. Use exhaustive tiny
generated schedules/options to verify mandatory sets, cardinalities, coarse
optimization and tie counts independently. Report aggregates by series and
block, pooled exact counts (descriptive, sharing vintage dependencies), stable
and changed observations, retention capacities and error splits. No model
inference, no CI across the shared-release series, and no hardware claim.

Source: Office for National Statistics licensed under the Open Government
Licence v.3.0. [Publisher terms](https://www.ons.gov.uk/help/terms-conditions).
[Original archive and supersession dates](https://www.ons.gov.uk/economy/grossdomesticproductgdp/datasets/gdpmonthlyestimateuktimeseriesdataset/current).
[Publisher table mapping the four fixed monthly series IDs](https://www.ons.gov.uk/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/april2026/pdf#page=26).
