# Add embedding capacity at an unchanged starting predictor

We added four or eight new rank directions per side to each of three
trained compact embedding checkpoints. At insertion, the four-direction
expansion reproduced the sampled GPU logits exactly and the eight-direction
expansion differed by at most 0.00000191. The pilot then took one SGD step
in the new directions with the original model frozen.

## Why growth can preserve the existing function

Let the current input or output table be E, and add a new factored
correction C D. Start with nonzero coefficient columns C and set D to
zero. The effective table is exactly E at insertion. When C and D are
jointly perturbed by t times dC and dD, the correction is
t C dD + t² dC dD. The coefficient perturbation only enters at second
order. If the effective table's gradient is G, the first-order gradient
for the inserted directions is C-transpose times G.

Lean verifies all three identities. Exact integer checks independently
reproduced them in 96 matrix fixtures across three shapes. The trained
model replay also checked that all newly added coefficient gradients
were zero and that the direction gradient matched the matrix projection
within 0.000000058. [Lean source](AppendEmbeddingRank.lean) · [Axiom audit](AppendEmbeddingRank.audit)

## One update with extra capacity

The coefficient columns live outside the trained coefficient span.
We compared bases fitted to calibration gradients with orthonormal random
bases of the same appended rank and column norm. Calibration used 48
training hosts and the audit used 48 other training hosts. The model
weights had already seen both groups during pretraining.

| Added directions per side | Basis | Input gradient captured | Output gradient captured | One-step audit loss saved |
| --- | --- | ---: | ---: | ---: |
| 4 | Aligned | 5.08% | 13.82% | 0.00108 bits/byte |
| 4 | Random | 0.27% | 0.16% | 0.000003 bits/byte |
| 8 | Aligned | 7.66% | 15.29% | 0.00110 bits/byte |
| 8 | Random | 0.38% | 0.31% | 0.000008 bits/byte |

The table reports three-seed means on the audit. Aligned additions saved
more loss than the matched random additions in every seed. Eight new
directions captured more gradient than four for every aligned checkpoint,
with a small change in the measured one-step loss. These are local
results for a fixed step on the training corpus. Learning over longer
exposure and performance on new publishers remain to be measured. HPG
job 55038815 completed on a university-wide RTX6000 GPU.
[Aggregate scores](append-embedding-rank-aggregate.json)

![Gradient capture and one-step loss reduction after inserting four or eight directions](../demo/append-rank-pilot.png)
