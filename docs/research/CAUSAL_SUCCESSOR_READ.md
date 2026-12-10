# Can a small memory reader use the older text?

Frozen SmolLM2-1.7B reached perplexity **5.36** with the correct
older text and **8.34** with short context on 8,192 targets from
16 Canadian audit reports. A small reader appended to the short
model retained **8.34**. On independent validation text every dot
and radial fit chose to bypass the reader.

![Validation loss rises with reader weight. Full older context lowers perplexity on Canadian reports.](../demo/causal-successor-read.png)

## Matched readers

From each 1,024-token window, both heads build the same 751 older
records. A record pairs the mean embedding of its preceding
16 tokens with the actual next token. The stored records all
precede the final 257 tokens. Queries use the model's frozen,
position-aligned states with 256 tokens of context. Both heads
compress the frozen features into the same fixed 128-dimensional
orthonormal subspace. They train rank-32 query and key maps and a
linear radius predictor, with 8,320 trainable parameters each.

Dot ranks keys by the inner product with a unit query. Radial
subtracts half the key's squared radius minus one. The subtraction
is the key-energy term of negative squared distance, up to a
constant shared across keys. All radii start at one, so the two
scores and the initial memory predictions agree. Both heads learn
key radii.

Three paired seeds train for two passes over 1,024 web windows,
using log loss with a fixed 10% memory mixture and all candidate
scores. Calibration uses separate archived validation windows and
the top 16 selected keys at temperature 10. All six fits picked
zero from the shared weight grid (0%, 2.5%, 5%, 10%, 20%, 35%).
Every tested positive weight increased validation loss. Calibration
choices were saved before diagnostic scores were computed.

## Prediction and intervention results

| Opened diagnostic panel | Scored tokens | Short | Selected dot | Selected radial | Fixed recency cache | Full context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived web | 65,536 | 8.89 | 8.89 | 8.89 | 9.20 | 7.85 |
| Canadian audit reports | 8,192 | 8.34 | 8.34 | 8.34 | 8.51 | 5.36 |
| Canadian targets occurring only in the older record span | 1,450 | 26.74 | 26.74 | 26.74 | 25.45 | 6.12 |

The value-shuffle control rotates the token identities in the
older record bank. It preserves the scores, selected keys, and
the complete bank's token multiset. The selected readers
ignore both the original values and the rotated values. At
zero weight, the probability mixture is exactly the native
distribution. The audit verified the recorded float32
round-trip within tolerance before reporting this exact tie.

For the Canadian panel, the four prespecified comparisons
were radial against dot, the short model, the recency cache,
and radial with shuffled values. The diagnostic gate required
all four simultaneous lower bounds above zero across 20,000
paired seed and report-pair bootstrap draws. Only the
recency-cache comparison was positive (0.01914 nats/token,
simultaneous interval [0.00737, 0.03023]). The other three
are exactly zero. These opened panels support a mechanism
diagnostic. The fit uses a dense training read and a sparse
evaluation read, and a single mixture weight for all targets.
The result leaves the roles of bank coverage, address quality,
training objective, and output mixing unresolved.

HiPerGator job **55116906** completed on one RTX 6000 in 50
seconds. [Aggregate scores and calibration receipts](causal-successor-read-aggregate.json)

## What follows from the score geometry

Let (m) be the dot margin for two keys. The radial rule
reverses a positive dot margin exactly when the winning
key's squared radius exceeds the rival's by more than
(2m). Equal radii preserve the ordering. This tells us
which changes in key geometry can affect ranking. A convex
memory mixture improves an individual target's probability
exactly when the reader assigns that target more mass than
the native model. These statements hold independently of the
training data. The diagnostic establishes no predictive gain
from the geometry of this trained append. [Lean proofs](SuccessorReadGeometry.lean) · [Axiom audit](SuccessorReadGeometry.audit)
