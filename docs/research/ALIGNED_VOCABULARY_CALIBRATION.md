# Does static vocabulary calibration account for the prediction gains?

The aligned embedding initializer lowered next-token loss on fresh encyclopedia
articles, but a separate token assignment test was inconclusive there. Here,
we keep ordinary next-token loss and give every frozen checkpoint its own
constant logit adjustment per vocabulary entry. This tests how much of the
observed loss gap can be reproduced by adjusting average token preferences.

Each bias vector is fitted on 48 hosts from the training partition, with a
quadratic penalty for large adjustments. Another 48 training hosts select
among the zero vector and three fitted penalty strengths. The model weights
already saw these hosts during training. The source panels used for scoring
were previously opened and remain outside calibration. All models retain
their full original context and weights.

If a model currently gives a token probability `p(t|x)`, adding bias
`b(t)` multiplies its unnormalized probability by `exp(b(t))`. For example,
an offset of `log(2)` doubles the odds of one token against any other token
whose offset is zero. The odds multiplier is constant across contexts even
though the change in the token's probability varies with the context.

After calibration, the aligned initializer still has lower loss than both
compact controls on web text, congressional reports, the Federal Register and
fresh encyclopedia articles. The book intervals continue to include zero.
The calibration changes no aligned point gap by more than **0.00335 bits
per byte** across all six sources. Every paired interval for the change in
gap includes zero. The result applies to the tested regularized static
correction, and leaves open the specific computation behind the encyclopedia gain.

![Native and vocabulary-calibrated aligned gains on six source panels](../demo/aligned-vocabulary-calibration.png)

| Source | Scored bytes | Calibrated gain over random [interval] | Calibrated gain over shuffled [interval] |
| --- | ---: | ---: | ---: |
| Web | 304,886 | +0.02043 [+0.00622, +0.04359] | +0.02940 [+0.02220, +0.03912] |
| Congressional reports | 2,373,861 | +0.03008 [+0.01630, +0.05086] | +0.03933 [+0.02774, +0.05738] |
| Federal Register | 65,536 | +0.01890 [+0.00045, +0.04381] | +0.03692 [+0.02389, +0.05321] |
| UK statutory instruments | 65,527 | +0.01115 [−0.00340, +0.03085] | +0.02452 [+0.01124, +0.04168] |
| Fresh encyclopedia | 65,532 | +0.07165 [+0.01482, +0.23173] | +0.08238 [+0.02379, +0.22040] |
| Fresh books | 65,528 | +0.05457 [−0.00597, +0.15743] | +0.04431 [−0.06817, +0.12342] |

Positive gains favor alignment. Each panel uses the same three paired seeds
and frozen checkpoints at 2,048 updates. The 95% intervals cover all 36
native, calibrated and attenuation comparisons simultaneously. Native grouped
losses reproduce the earlier scoring. HPG job 55033436 completed on a
university-wide RTX6000 partition, and local NumPy aggregation reproduced all
36 estimates and interval endpoints. [Aggregate scores](aligned-vocabulary-calibration-aggregate.json)

For an objective with ridge strength `λ > 0`, the squared gradient norm
divided by `2λ` bounds the remaining objective gap under the global convex
tangent bound. Lean checks the ridge tangent and gap inequalities. The
largest numerical gap estimate in the primary fits was below 0.000018 nats
per token for the penalized objective. [Lean source](VocabularyRidge.lean) · [Axiom audit](VocabularyRidge.audit)

The three-strength grid selected 0.01 for all 15 fits. The fit audit gains
from calibration ranged from 0.00006 to 0.00274 bits per byte. A separately
locked sensitivity run added strengths of 0.03, 0.1 and 0.3 after the
early fit-only audit selections and before collecting evaluation scores.
Thirteen fits still selected 0.01 and two random-basis seeds selected 0.03.
The wider grid changed the largest between-model point gap by 0.00106 bits per
byte and preserved every interval's relation to zero. The same local audit
reproduced all 36 sensitivity intervals. [Sensitivity receipts](aligned-vocabulary-calibration-sensitivity.json)
