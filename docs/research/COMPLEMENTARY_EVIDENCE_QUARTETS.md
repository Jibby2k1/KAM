# Two reports can be necessary and still combine additively

We used real shape measurements to construct a four-choice task in
which exactly two candidates satisfy either observation alone, and
exactly one satisfies both. A symbolic additive rule solves every
case. On this prompted task, the frozen reader remains below the
50% ceiling for a single report, even with both reports available.

![An observed measurement quartet with two thresholds, and three ways of combining the reader scores](../demo/complementary-evidence-quartets.png)

## A balanced geometry test

The Dry Bean archive supplies image-derived aspect ratio and extent
measurements for seven varieties. For each variety, divide the observed
values at the within-variety medians and select 16 quartets, one specimen
in each cell of the binary cross. The input uses either the original
measurements rounded to four decimals, with the threshold rules, or
the resulting category codes. For each quartet score all four possible
targets equally, with the same shuffled label order. This gives
112 disjoint quartets and 448 target trials per condition. Exactly
25% and 50% are the best achievable average accuracies with zero or
one report under that balance. A field of zero means unavailable.
The preparation checks that switching any report changes exactly one
token and leaves all other input positions fixed.

| Presentation | No reports | First only | Second only | Both | Additive score recombination |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rounded measurements and thresholds | 25.0% | 27.5% | 25.4% | 29.2% | 27.9% |
| Explicit categories | 25.0% | 29.9% | 33.5% | 36.4% | 32.4% |

The additive reference adds the reader's separate-report logits and
subtracts its no-report logits. With explicit categories, the joint
prompt improves over that reference by **4.0 percentage points
[1.1, 6.9]** and **0.613 nats per answer [0.558, 0.671]** in
four-choice log loss. The numeric joint accuracy gain is **1.3
points [−2.0, 4.5]**. Explicit categories improve joint accuracy
over the numeric rendering by **7.1 points [3.6, 10.9]**. Neither
presentation reaches the registered joint gate. Intervals resample
whole quartets within variety.

## Does the no-report response mask useful evidence?

On the same opened panel, subtracting the four no-report logits
before choosing an answer improves explicit-category accuracy
from **36.4% to 41.3%**. The paired gain is **4.9 points [1.8, 8.0]**.
The corresponding numeric gain is **−2.2 points [−5.8, 1.3]**.
The adjustment uses no labels and follows the original experiment.
It shows sensitivity to the choice-score offset in this format,
with accuracy still below the one-report ceiling.

## Why the task needs two observations

For a target with first category 2 and second category 2, the first
report excludes the two rows left of the vertical threshold. The second
excludes the two below the horizontal threshold. Their intersection is
one specimen. A score that gives one point for matching each report has
a unique winner as soon as both reports are known. Lean verifies the
single-report ambiguity, the unique intersection and the general case
of strictly positive independent score margins. It also verifies that
one report cancels exactly in a target-foil contrast when the foil
shares its category.

The underlying measurements are observed. The report and answer task
is constructed. The experiment compares a fixed Mistral
checkpoint and output format, with no fitted fusion head or learned
transfer. A failure to outrank the one-report ceiling is a limitation
of this reader and interface on the fixture.

[Dry Bean archive and measurement definitions](https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset) ·
[Lean proof](ComplementaryEvidence.lean) · [Compiler and axiom audit](ComplementaryEvidence.audit.txt) ·
[Registered aggregate](complementary-evidence-quartets.json) · [Offset diagnostic](complementary-evidence-offset.json)

HiPerGator jobs 55205972, 55205983 and 55206300 sealed the layouts,
scored the reader, and reran the no-report-offset diagnostic.
