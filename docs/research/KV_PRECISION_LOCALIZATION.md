# Which arithmetic changes the memory preference?

The exact two-record swap previously gave different preference signs
when the same anchored suffix was replayed in BF16 or FP32. To locate
this difference, we crossed four arithmetic choices with the same
frozen parameters, inputs, and memory budget. Each label in the
factorial reads **residual, attention, MLP, final norm**. B denotes
BF16 and F denotes FP32. The same FP32 vocabulary projection and
log-probability computation score every arm.
[Earlier causal subspace and precision comparison](KV_CAUSAL_SUBSPACE.md)

The post-attention anchors and old K/V packets have the same
underlying values across arms. The attention factor includes the
branch input norm and output projection. Attention dot products and
the mixture already used FP32 in the original replay and stay wide.
The MLP factor includes its input norm. The separate round-trip arm
uses wide branches and casts the result of each FP32 residual sum
back to BF16. In the ordinary BF16 residual arm, both sum operands
are cast before the addition. All arms use the same parameters.
The identical-endpoint fixture produces zero margin in every arm.

On **46,080 web pairs** and **16,384 New Zealand report pairs**, both
precision extremes exactly reproduce the previous archived score
differences. The preference statistic compares the signs of matched
next-token score differences. Ordinary NLL uses the original record
choice and ignores hindsight. These results describe the frozen
reader on two existing panels.

## Why weak margins can flip

If the scores of two candidates each change, the error in their
difference is bounded by the sum of the endpoint error bounds. A
shared additive shift cancels. A strict ordering is guaranteed to
survive when the original gap exceeds the sum of the bounds. Lean
checks both statements and exhibits a tie at the boundary. The proof
does not estimate the neural suffix's numerical error, which we
measure directly in this experiment. [Lean proof](MarginStability.lean)
· [Axiom audit](MarginStability.audit)

## The narrow steps interact

![Measured sign agreement with full FP32 across the four-factor grid, with paired intervals for single-component changes](../demo/kv-precision-localization.png)

| Arithmetic choice | Web agreement with FP32 | New Zealand agreement with FP32 |
| --- | ---: | ---: |
| All four components BF16 | 51.44% | 50.31% |
| Only attention BF16 | 62.24% | 61.26% |
| Only MLP BF16 | 53.04% | 52.99% |
| Only final norm BF16 | 57.43% | 57.24% |
| Only residual addition and storage BF16 | 53.29% | 52.66% |
| Separate residual round trip after FP32 sums | 53.68% | 53.44% |
| All four components FP32 | 100% | 100% |

Widening any single component from the all-BF16 baseline leaves the
paired preference gain unresolved on both panels. Conversely, keeping
just one component narrow substantially reduces agreement from the
all-wide reference. The residual round trip shows that independently
rounding the sums after otherwise wide operation is sufficient to
lose much of the exact ordering. The best partly wide factorial
configuration leaves only the attention branch narrow. It still
agrees with the reference about 62% of the time.

Ordinary loss is far less sensitive in these panels. Widening all four
components changes base-branch perplexity from **9.08794 to 9.08787**
on web text, and **8.42076 to 8.41903** on reports. The paired ordinary
loss intervals for all arms include zero on both panels. A more
stable exact swap label and a more accurate next-token predictor are
separate outcomes. The four-factor replay and audit completed as HPG
jobs **55164945** and **55164986** outside Bala.
[Full factorial with grouped uncertainty and loss](kv-precision-localization.json)

## One rounding error for both candidates

![Independent rounding preserves about 54% of reference preferences, while common base or mean rounding preserves more than 97% on both panels](../demo/kv-shared-rounding.png)

A follow-up preserves the base branch's BF16 round trip while
applying exactly the same residual shift to each alternative.
If the unrounded base is `a` and the alternative is `b`, the
rounding error `e` of `a` shifts both endpoints to `a + e` and
`b + e`. Their difference stays `b − a` in real arithmetic. The
comparison uses the model's actual FP32 downstream responses and
tests that the base branch's next-token scores remain identical
to those from independent rounding.

| Residual rounding | Web agreement with FP32 | New Zealand agreement with FP32 |
| --- | ---: | ---: |
| Independent round trip | 53.68% | 53.44% |
| Shared base error | 97.53% | 97.50% |
| Shared mean error | 97.49% | 97.42% |

The gains for the base-referenced method are **+43.85 [43.21, 44.46]**
and **+44.07 [42.87, 45.26]** percentage points on web hosts and
reports, respectively. The intervals resample whole hosts or reports.
For the largest 10% of fully wide margins, the base-referenced
method agrees on every measured pair in both panels. Every unedited
base-branch next-token log probability is bitwise identical to the
independent round trip. The implementation uses wide branches and
preserves their differential state in FP32. This is a correction
for paired measurement and candidate supervision, with inference
benefit and deployment cost still to be evaluated.

The first launch rejected an absolute Float32 error tolerance at
large residual coordinates before scoring. The corrected check
forms the shared shift in Float64, then verifies the stored FP32
differences with a scale-dependent round-off bound. HPG GPU replay
**55165449** and CPU audit **55165450** completed outside Bala.
[Shared-rounding comparative audit](kv-shared-rounding.json)
