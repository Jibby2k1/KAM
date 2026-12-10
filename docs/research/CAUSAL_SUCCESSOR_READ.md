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

## Where the reader lost predictive information

A separate replay used the same frozen heads and 49,152
archived validation targets. A matching token was present
somewhere in the older bank on **59.92%** of targets. The
dot shortlist found a matching token on **14.07%** and the
radial shortlist on **14.03%**. Suppressing the radial
head's energy term while keeping its learned projections
and radii fixed changes its first-ranked record on **13.50%**
of targets. The radially induced ranking changes were large
enough to see. The two learned rules recover comparable target
coverage.

![Candidate coverage and two oracle comparisons at 2.5% memory weight](../demo/successor-mechanism.png)

At 2.5% weight, the learned radial read adds **0.01992**
nats/token of validation loss. The dense replay adds
**0.01452**, close to adding **0.01432** from a uniform
read of the full bank. A label-aware oracle that can put
all its memory mass on a correct token within the existing
top 16 lowers loss by **0.00306**. The oracle allowed to
find the correct token anywhere in the bank lowers loss by
**0.20142**. These are conditional ceilings for this memory
bank and fixed dose. The oracles receive the true token for
scoring. The larger gap is between the selected records
and the available records.

For memory-to-native target probability ratio (r), the
exact change in loss at dose (alpha) is
(-log(1+alpha(r-1))). The slope at zero is (1-r).
It was negative for two of three seeds in each top-16 arm,
so the finite calibration grid leaves infinitesimal gains
open on this same validation sample. For any fixed set of
ratios with nonnegative aggregate slope, Lean verifies that
no constant nonnegative dose lowers aggregate loss while
every mixture factor stays positive. This certificate applies
to one seed in each arm on this replay. All nonzero grid
points still lost for every fit.

The replay matched the original calibration score at 2.5%
within (2	imes10^{-6}) nats per token per seed. HiPerGator
job **55117488** completed on one RTX 6000 in 19 seconds.
[Aggregate replay scores and seed ranges](successor-mechanism-aggregate.json) · [Lean proof](SuccessorReadDose.lean) · [Axiom audit](SuccessorReadDose.audit)
