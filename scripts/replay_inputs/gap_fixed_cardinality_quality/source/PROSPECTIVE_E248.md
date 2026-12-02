# E248 fixed-cardinality GAP serving replay

E236 reproduced all E209 raw label columns on the pinned RTX stack. It found a numerical change at B8 to B1 and B8 to B16, exactness when rotating rows without changing their peers, and zero occasions where the paired prompt would require width promotion. E248 tests changing peers at unchanged physical shape. Only the original 384 E209 logical cases and the untouched Llama, seed-731201 KAM and matched seed-731201 dot checkpoints enter the replay.

## Numerical replay

Run the original E209 batch schedule first, including both short final batches. Require 768 of 768 views exactly equal to the authenticated original E209 reference columns, using a bitwise comparison of both BF16-derived float32 columns. Change peers by cyclically shifting each physical row slot by its slot index across original batches that have the same width and actual batch cardinality. Keep the focal row index, token carrier, kept positions, absolute score position, precision, reader, and model fixed. Single-batch shape groups preserve the original batch. Audit independently that the new schedule has exactly the original coordinates, tokens, positions, physical row slots and per-batch shapes, and that every eligible peer set changed.

Replay all 768 views, including 752 with changed peers and 16 preserved views. Report exactness by physical shape. The preserved subset consists of the width-128 B6 tail, width-256 B2 tail, and single width-384 B8 batch. Require all 768 bitwise exact against the fresh original-layout replay. Scalar IEEE-754 packing independently checks the vector comparison including signed zero. Remove timing eligibility whenever any native reference or treatment comparison fails.

## Paired saturated schedules

A public opaque ID hash assigns one presentation per logical request. It does so without opening original presentation assignments or using score values. Group the requests by the width and actual historical cardinality of their paired views, then use increasing opaque request ID inside each shape. A full logical unit of B requests uses one B-view launch for the one-view schedule and two B-view launches for the mirrored schedule. A short logical unit has B/2 requests. Its one-view and mirror schedules both launch B physical views. For one view, the other blind presentations of the same requests fill the unoccupied physical rows. Transfer only the selected rows and handle one logical response per request. The mirrored schedule transfers and combines both focal rows per request.

| Width | Physical cardinality | Matched logical units | Logical requests | One-view launches | Mirror launches | One-view filler rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8 | 13 | 100 | 13 | 25 | 4 |
| 128 | 6 | 1 | 3 | 1 | 1 | 3 |
| 192 | 8 | 32 | 256 | 32 | 64 | 0 |
| 256 | 8 | 3 | 20 | 3 | 5 | 4 |
| 256 | 2 | 1 | 1 | 1 | 1 | 1 |
| 384 | 8 | 1 | 4 | 1 | 1 | 4 |
| Total | | 51 | 384 | 51 | 97 | 16 |

Each arm must first reproduce exact raw columns for all 384 selected focal views and all 768 mirrored views on its native serving schedule. Use the same full-only assembly in both schedules. Assemble the assigned-view margin for one view and the half-difference between assigned and opposite margins for the mirror. These internal values are uncalibrated. Neither scheme uses outcomes to select a view, and human labels and original directional assignments remain sealed. No private result rows are persisted.

Measure seven paired sweeps over all 51 matched logical units, with the starting schedule alternating by pair and checkpoint. Each measured sweep includes fixed-width tensor construction, forward and label extraction, focal-only device-to-host transfer, synchronized logical response assembly, and host dispatch overhead. Device observation measures the segment from the model forward through focal row selection. Timing begins with ready pretokenized requests and a frozen shape schedule. It excludes network arrivals, queues, raw source loading, tokenization, and semantic grading. Report p50 and p95 whole-sweep and matched logical-unit wall clocks, matched logical-unit device clocks, and sustainable logical requests per second. Device and wall percentiles use the same registered requests. A practical result requires at least +25% median paired whole-sweep throughput per fixed checkpoint. Reported latency covers matched logical units under saturation, and results are conditional on the fixed checkpoints. Timing promotion requires exactness in all three arms, and a cross-arm practical finding requires the throughput gate in all three. The opaque assignment rule still requires separate semantic qualification.

## Admission and custody

Run on one Joel RTX PRO 6000 with the pinned BF16 reader, exact E209 packages, and one sequential array task per fixed checkpoint. Generated admission warms both assembly paths at all six actual width/cardinality shapes. It checks source-free reference canaries, independently verifies exact full-only and focal transfer parity, and projects the complete baseline, peer, serving qualification and timing work before opening the held token wire. Use the 420-second projection, 540-second application, 10-minute physical, and 40 GiB GPU allocation or reservation limits. Authenticate E209 release controls before native use. Human answers, direction assignments, and prior E226 or E236 per-view values are outside the experiment. Release only count, timing and digest aggregates, sealed by checkpoint and independently verified.
