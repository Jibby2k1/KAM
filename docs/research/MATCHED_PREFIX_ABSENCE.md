# Correct older context helps when no prefix contains the next token

In two audit-report collections, the correct older passage lowered
next-token loss even when the correct passage and both replacement
passages all lacked the next token. On the fresh UK collection,
perplexity on these targets was **43.19** with the intact passage,
**47.33** with another passage from the same report, and **49.02**
with a passage from a different report. The short model scored
**48.51**. Each view uses the same recipient and token positions.

![Paired native context effects on Canadian and UK audit reports](../demo/matched-prefix-absence.png)

| Panel | Matched targets | Gain over short | Gain over same-report swap | Gain over other-report swap |
| --- | ---: | ---: | ---: | ---: |
| Canadian audit reports | 1,502 | 0.08673 [0.03575, 0.14697] | 0.03617 [0.00275, 0.08549] | 0.07193 [0.04329, 0.10036] |
| UK National Audit Office | 1,764 | 0.11617 [0.06918, 0.16033] | 0.09143 [0.04728, 0.15384] | 0.12661 [0.07210, 0.18458] |

Gains are nats/token. The simultaneous 95% intervals resample
eight fixed report pairs separately within each collection. The
Canadian panel is an opened sensitivity analysis. For the newly
sealed UK panel all eight pair means also favor intact over each
swap. This result measures the native backbone without training
or testing an additional attention head.

## Match availability before comparing content

Keep the final 257 tokens of each window fixed. The full model
receives 767 older tokens at identical positions across three
conditions. The intact condition uses the original passage.
The same-report view swaps that passage with the prefix from
the fixed alternate slot of the same report. The other-report
view uses the corresponding slot in a fixed donor report.
Donor assignments are reciprocal and set by report identifiers
and slots before observing any probabilities. The short model
uses its native 256-token context at the original positions.

The evaluation subset requires the target token to occur in
none of the three older prefixes. It is used only to aggregate
prediction scores. In the earlier analysis, absence was checked
only in the intact prefix, leaving the same-report replacement
free to contain the answer token. Matching across all three
prefixes changes the evaluated subset and exposes a passage
advantage in the Canadian panel. The new UK panel replicates
that comparison. Neither evaluation isolates which elements of
the passage contribute to the advantage.
[Earlier Canadian result](NATIVE_CONTEXT_SUPPORT.md)

The UK cohort contains 16 reports dated June 17 to December 2,
2026, with four nonoverlapping windows per report. An exact
32-token span audit found zero matches for the chosen windows
across 182,696,112 offsets in 43 archived roles. The base model’s entire
training corpus was unavailable for this check. [Official UK report catalog](https://www.nao.org.uk/report_types/value-for-money/?post_type=report) · [Source and overlap receipt](nao-native-context-source.json)

## A limit of purely lexical memory

Let (p) be the short model and (r) a copy distribution on
tokens seen in the older passage. A scalar mixture (q=(1-a)p+ar)
assigns a missing token (y) probability ((1-a)p(y)).
For two such tokens, the common factor cancels in their odds.
Even a different copy weight for every prefix leaves the relative
probability of missing tokens unchanged. With a nonnegative copy
weight below one, it also cannot lower log loss for a missing target
against the fixed short distribution. The Lean statements formalize
these restrictions. The observed probability gains motivate testing
memory values that carry more than token identity.
[Lean proof](CopyComplement.lean) · [Compiler and axiom audit](CopyComplement.audit)

HiPerGator jobs **55130141**, **55130664**, and **55130665**
completed the Canadian replay, UK overlap audit, and UK scoring.
[Canadian aggregates](matched-prefix-absence-canada.json) · [UK aggregates](matched-prefix-absence-nao.json)

## The native model changes the relative odds of unseen tokens

The complement is the set of vocabulary tokens absent from all
three prefixes. It is the same set for each view and is fixed
before consulting any target. For a target in that set, exact
token loss splits into the loss of assigning mass to the set and
the loss of choosing the target conditional on the set. The
native model improves the second term.

![Conditional and membership contributions to the next-token gains](../demo/complement-shape.png)

| Panel | Conditional gain over short | Conditional gain over same-report swap | Conditional gain over other-report swap |
| --- | ---: | ---: | ---: |
| Canada | 0.15645 [0.10524, 0.23694] | 0.06582 [0.01921, 0.12941] | 0.12455 [0.10133, 0.16338] |
| UK | 0.16209 [0.12115, 0.20195] | 0.09314 [0.04326, 0.16894] | 0.15690 [0.10752, 0.21423] |

The conditional gain over same-report replacement persists
when normalizing the vocabulary to unseen tokens. In Canada the
membership term partly offsets it by **0.02965 nats/token**.
On UK text the membership term against the same-report swap is
**−0.00171 [−0.01985, 0.01464]** in gain units. These are
simultaneous intervals over the six membership and choice
contrasts within each collection. A scalar copy mixture has a
constant probability multiplier on this entire set and therefore
has **exactly zero** conditional effect there. This gives a
behavioral requirement for a richer memory read to recover the
full-context advantage.

HiPerGator array **55131142** passed the normalization fixture
and reproduced all primary shared-absence losses within the
per-window numerical tolerance. [Canadian decomposition](complement-shape-canada.json) · [UK decomposition](complement-shape-nao.json)
