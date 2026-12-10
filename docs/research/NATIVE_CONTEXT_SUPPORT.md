# How much native context gain survives without a matching token?

With untouched SmolLM2-1.7B, full context lowers loss even when
the next token never appears in the older prefix. On **2,193** such
targets in 16 Canadian audit reports, intact full context gains
**0.09796 [0.06274, 0.13866] nats/token** over the short model.
Against an equal-length prefix from another part of the same report,
the gain is **−0.04984 [−0.11310, 0.01671]**. These simultaneous
intervals retain both reports in each donor pair.

![Full-context gains within and outside token support and paired Canadian intervals](../demo/native-context-support.png)

| Opened panel | Token in intact older text | Targets | Short perplexity | Full perplexity |
| --- | --- | ---: | ---: | ---: |
| Canadian audit reports | Present | 5,999 | 5.40 | 3.06 |
| Canadian audit reports | Absent | 2,193 | 27.41 | 24.85 |
| Archived web | Present | 40,214 | 4.74 | 3.99 |
| Archived web | Absent | 25,322 | 24.15 | 22.95 |

Tokens absent from the older prefix account for **5.94%** of
the observed full-versus-short loss reduction on Canada and
**15.74%** on the archived web panel. These percentages divide the
loss reduction summed over absent targets by the reduction summed
over all targets. They measure where the gain occurs. The presence of
a matching token alone does not show that the native model copied it.

The two native predictions use the same next-token identities and
positions. The 767-token older prefix is the part unavailable to the
short model. Absence is defined using the intact older text. A
different prefix from the same report can contain a copy of a token
that was absent from the intact prefix. The replacement controls
length and report identity, and it does not hold token support fixed.
The comparison therefore leaves the effect of specific correct
older context unresolved for this subset.

A convex mixture with a pure copy distribution gives an absent
target zero memory probability and shrinks its native probability
in proportion to the mixture weight. A within-shortlist
conditional edit leaves an absent target unchanged. Native full
attention has neither restriction. [Mixture and normalization proofs](FROZEN_RECEIVER_CROSSOVER.md#what-the-receiver-changes)

The replay uses previously opened sources and makes no fit or
calibration decisions. It reproduces the all-target Canadian
perplexities from the original matched history experiment.
HiPerGator **55129400** completed on one RTX 6000 in 29 seconds.
[Aggregate scores and audit counts](native-context-support-aggregate.json) · [Original source and substitutions](CANADA_NATIVE_CONTEXT.md)
