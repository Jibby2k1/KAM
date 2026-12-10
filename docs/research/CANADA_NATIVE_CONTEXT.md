# Native attention uses the right older text on new audit reports

On **8,192 next-token predictions from 16 Canadian audit
reports**, untouched SmolLM2-1.7B reduced perplexity from
**8.34 to 5.36** when it received the correct older text.
Substituting an equally long earlier passage from the same
report worsened loss, even with the local suffix, target
tokens, and position IDs held fixed. A passage from a
different report hurt more in point estimates.

| Native context | Perplexity | Intact-history loss reduction vs this arm (nats per token) |
| --- | ---: | ---: |
| Untouched 256-token short context | 8.34 | +0.442 [0.358, 0.516] |
| Full context, earlier text swapped within report | 6.83 | +0.242 [0.144, 0.333] |
| Full context, earlier text swapped between reports | 7.69 | +0.360 [0.287, 0.431] |
| Full 1,023-token intact context | 5.36 | Reference |

All three prespecified contrasts clear zero under one simultaneous
95% interval family. Each of the eight paired-report components
has a positive point effect in all three comparisons. Both proxy
prefixes are causal interventions; their perplexities describe the
same targets under changed context. [Aggregate measurements](canada-native-context-aggregate.json)

![Correct older text beats local context and both matched prefix substitutions](../demo/canada-native-context.png)

A fixed short-context recency cache with the correct prefix gives
8.50 perplexity overall. On the 1,454 targets whose token occurs
in older text but has not yet occurred in the preserved recent
suffix, the same cache helps slightly in point estimates. Native
full attention gains 1.471 nats per token there versus 0.219 on
other targets. This stratum is descriptive and uses target
identity after prediction. These findings qualify an evidence
channel for a causal reader experiment. They do not rank trained
readers or architectures.

## Source qualification

We froze 2026 English audit documents from the Office of the
Auditor General of Canada. The first source-only extraction
qualified 13 reports. Before scoring, we refined the start grid
from 1,024 to 256 tokens and kept four nonoverlapping windows
from distinct ordered portions of each of 16 reports. The exact
audit found zero matches for 62,957 selected 32-token sequences
across 182,632,560 offsets in 42 archived same-tokenizer tapes,
including prior training, validation and held paths. This is an
archive overlap check. The reports postdate the released base
model. HPG 55115978 completed on one university RTX PRO 6000.
The 20,000-draw bootstrap resamples the eight report pairs and
gives the same intervals under arm-first and contrast-first
aggregation. [Official audit catalog](https://www.canada.ca/en/auditor-general/our-work/audit-reports.html) · [Pinned SmolLM2 revision](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/commit/effd688a12921b4cc83e3312b6feb579f70f9c71) · [Source and overlap receipts](canada-native-context-source.json)

## Why an independent read can matter

A deterministic write computed from a short-context state
leaves two inputs indistinguishable whenever the state is
identical. The short model's states match exactly under these
prefix substitutions, and full context can respond differently.
Lean verifies the general collision property and shows that a
single probability prediction for two distinct equally weighted
targets has mean log loss at least log 2. The latter is a
finite bound conditional on an exact shared prediction and two
different targets. It makes no frequency claim about these
reports. [Lean source](LocalStateCollision.lean) · [Axiom audit](LocalStateCollision.audit)
