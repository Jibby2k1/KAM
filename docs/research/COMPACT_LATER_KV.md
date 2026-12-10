# How many older records do later layers need?

In frozen SmolLM2-1.7B, allowing the later twelve layers to read
64 shared older records per query preserves **84–92%** of their
unrestricted next-token gain across the web development panel
and two opened audit-report panels. The same rule preserves
**81–82%** of their conditional gain on tokens absent from the
older text. Here the model consumes the original stored values
inside attention. Earlier experiments tested a separate residual
write into the hidden state. [Receiver placement comparison](RECEIVER_SITE_COMPARISON.md)

![Prediction gain versus distinct older records per query across three panels](../demo/compact-kv-tradeoff.png)

| Panel | Scored targets | Shared 64 gain | Unrestricted later gain | Fraction preserved |
| --- | ---: | ---: | ---: | ---: |
| Web development | 23,680 | 0.04893 | 0.05822 | 84.0% |
| Canada | 8,192 | 0.19756 | 0.21434 | 92.2% |
| UK audit reports | 8,192 | 0.14680 | 0.16378 | 89.6% |

Gains are nats/token over native short context. Unrestricted later
access leaves the first twelve blocks closed to older text. Native
full context includes earlier access as well. The figure labels
points by the record budget per head and places them at the measured
number of distinct older records read across all heads. At the
64-per-head cap, headwise dot reads on average **482** distinct
older records per web query across the heads in a single layer.
Shared cosine gives every head the same 64 records.

On web development, the shared rule gains **0.04893 [0.03729, 0.06240]**
over short. At matched per-head count it trails headwise dot by
**0.00854 nats/token**, with a simultaneous interval
**[0.00590, 0.01134]** for the headwise advantage. The evenly
spaced 64-record comparison gains **0.00119 [−0.00329, 0.00564]**.
Intervals resample hosts as units and cover the registered
64-slot contrasts jointly.

## Why the records matter

Every arm retains all allowed recent causal links. For selecting
older positions, the headwise rule uses native dot scores and
the shared rule averages cosine scores across heads. After
selection, all heads compute their original scaled dot weights
over the retained keys. They then read the original values.
These experiments inspect the complete older candidate bank
to select records. They measure the number accessed per query
and layer. A fixed cache budget across queries and serving speed
remain separate questions.

![Older attention mass and paired effect of rotating the stored values](../demo/compact-kv-values.png)

The right panel uses a symmetric logarithmic scale to show both
the last-layer and all-layer rotation effects.

On web development, shared 64 retains **83.85%** of the mass
assigned to older tokens at its current query state. Headwise dot
retains **91.60%**, and uniform spacing retains **73.36%**.
Rotating the shared rule’s older value assignments at the last
layer costs **0.01744 [0.01338, 0.02195] nats/token** overall
and **0.02426 [0.01697, 0.03196]** on targets absent from the
older text. The final-layer queries, keys, retained addresses
and weighting rule agree across that pair. Rotating all twelve
layers causes a much larger loss. That intervention also allows
later queries to change in response to earlier rotations.

## What retained mass guarantees

For one fixed attention row, let (m) be the mass on all retained
keys, including the unpruned recent ones. Let (u) be the
conditional mean of the retained values and (v) the conditional
mean of omitted values. The unrestricted output is
(mu+(1-m)v). The difference from the renormalized output
(u) has norm ((1-m)lVert v-uVert). The effect of
discarding a set depends on how much mass it had and what the
discarded values carry. The identity concerns one fixed query
and value set. End-to-end prediction depends on subsequent
layers and the native output head.
[Lean proof](RetainedValueBound.lean) · [Compiler and axiom audit](RetainedValueBound.audit)

The custom unrestricted attention path matches the native later-open
control within **0.00193 nats/token** in all ordinary and
conditional means. These are BF16 numerical checks, and they are
separate from earlier bitwise native endpoint controls. The three
diagnostic jobs completed under HiPerGator array **55145334**.
[Web aggregate](compact-kv-web.json) · [Canadian aggregate](compact-kv-canada.json) · [UK aggregate](compact-kv-nao.json)

## Held transfer to Audit Scotland

After selecting shared 64 on development, we froze the rule and
evaluated it on **8,192 targets from 16 previously unused council
reports**. Perplexity is **13.76** for short context, **10.97**
with shared 64, and **10.75** with unrestricted later access.
The shared rule preserves **92.1%** of the unrestricted gain in
ordinary loss. Its gain over short is **0.22690 [0.14761, 0.31804]**
nats/token. Headwise dot at the same count per head gains
**0.24662**, using about **479** distinct older positions across
heads per query and layer.

![Held Scottish gains in ordinary and conditional likelihood](../demo/compact-kv-scotland.png)

Among **2,263** targets absent from both older passages, the
shared rule preserves **78.2%** of the point gain from unrestricted
later access. The conditional gain over short is **0.01567
[−0.00473, 0.03554]** nats/token. The joint transfer criterion
required a positive simultaneous lower bound for this comparison
as well. The ordinary prediction benefit transfers, and the
conditional gain over short remains unresolved.

With held addresses and weights fixed in the last layer, intact
values beat rotated values by **0.01155 [0.00576, 0.01855]**
nats/token overall and **0.01497 [0.00454, 0.02093]** on the
conditional score. For the separate whole-stack rotation, the
corresponding gaps are **5.05526** and **5.74337**. Intervals
preserve the eight pairs of council reports as the resampling
units. The unrestricted custom/native controls agree within
**0.00089 nats/token** on this held collection.

The publisher, checkpoint, and development gate were sealed
before held scores. Two source-only intake attempts left fewer
than 16 qualifying councils and stopped before scoring. The final
inventory broadened the official catalog within the original 2026
publication window, kept one annual report per council, and used
a deterministic low-overlap assignment for four windows per
council. The selected windows have **zero** exact 32-token matches
across **182,759,664** offsets in the declared archive. The
64-record rule and transfer decision criteria stayed fixed.
HiPerGator jobs **55146459** and **55146460** completed the
source audit and fixed scoring. [Audit Scotland catalog](https://audit.scot/publications/search?type%5Bannual_audit%5D=annual_audit) · [Source receipt](compact-kv-scotland-source.json) · [Held scores](compact-kv-scotland.json)
