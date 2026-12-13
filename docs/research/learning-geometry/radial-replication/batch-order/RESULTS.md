# An early shuffle changes what the heads do, even with intact batches

Train four copies with the same initial weights and the same 1,024 batches. Keep every example in its original batch and slot. Cross two orders for batches 1–128 with two orders for batches 129–1,024. Then run a common second pass. The effect of changing the early order is still visible after 2,048 updates.

![Layer-two head roles from four schedules per start](plane.png)

Each point is one schedule. Each segment joins schedules differing only in the early order (green) or only in the later order (orange). Close endpoints can overlap. For three heads, centering removes their shared mean. The two remaining coordinates are (h₁−h₂)/√2 and (h₁+h₂−2h₃)/√6. These preserve all relative distances. Each small panel is recentered around the four-schedule average. No head sorting or matching is fitted.

| Layer-two measurement | Dot early minus late | Radial early minus late |
|---|---:|---:|
| Older attention, squared fraction | .01664 [.00119, .03756] | .00777 [.00083, .02255] |
| Loss sensitivity, squared nats per target | .000870 [.000031, .002375] | .000571 [.000060, .001538] |

The entries compare mean squared changes across heads. They are not improvements in model loss. We measured attention beyond the three most recent positions on eight fixed development windows. Separately, we restricted each head to those three positions and measured the effect on calibrated loss over 1,024 PNNL reports with 150 targets each. Loss estimates remove report self-pairs before squaring the mean. Both scorers passed the primary test. Early attention differences at update 128 also aligned with final relative attention and loss sensitivity for both scorers in this sample. The earlier example-shuffle study left the radial loss alignment unresolved.

All 12 new initialization and order bundles favored early shuffling in the attention comparison for each scorer. Suppression costs agreed in 11/12 dot and 12/12 radial bundles. Removing any one bundle left all four primary means positive, though a single bundle accounts for up to 49.1% of a primary gap. The 24 paired intervals use 50,000 draws crossing starts and reports. Independent computation reproduced every decision across 96 fits and 672 checkpoints.

This rules out changing batch membership as a necessary ingredient in this setup. The training schedule, optimizer history and evolving representation remain entangled. The PNNL reports were previously opened. No architecture advantage, preferred shuffle or universal critical period follows.

[Protocol](PLAN.md) · [Rules](STATS.md) · [Intervals](tests.csv) · [Starts](starts.csv) · [Audit](audit.log)

[Explore checkpoints](https://www.raulv.dev/KAM/head-paths.html#intact) · [Independent audit](audit.log). The largest single start contributed up to 49.1% of the summed primary gaps. Removing any one start left all four primary mean gaps positive.
