# Both cues move the reader’s scores, but complete families remain unsolved

The frozen Llama reader answered **43/96** invented rule-by-scenario queries correctly in both answer orders and **0/24** complete four-view families. It missed both competence thresholds. Supplying both cues produced a mean **2.475-logit** signed interaction, compared with exactly zero when either cue was hidden. The score response is measurable even though no family is solved in both orders. [Frozen rules](PROSPECT.md) · [Aggregate receipt](canary.safe.json)

| Evidence available | Ordinary | Reversed | Both orders | Complete families | Signed interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rule and scenario | 73/96 | 53/96 | 43/96 | 0/24 | +2.475 |
| Rule and scenario with nuisance | 71/96 | 57/96 | 42/96 | 0/24 | +2.311 |
| Scenario only | 45/96 | 45/96 | 33/96 | 0/24 | 0 |
| Rule only | 47/96 | 45/96 | 10/96 | 0/24 | 0 |

With either cue omitted, opposing-label prompts were identical at the token level and returned exactly equal scores. Both single-factor arms were correct on half of their non-tied presentations. The nuisance sentence changed the signed interaction by **−0.164 [−0.300, −0.046] logits**, with the paired both-order accuracy change at **−1.04 [−6.25, +4.17] points**. These pointwise intervals resample whole invented families and describe this fixed reader and prompt.

One HPG L4 job (`54083777`) scored 768 presentations. After seal `7a0ce340bef8627f56ccde28174ebeda4f009b738b35b94c942bc90fe10e50e8`, CPU job `54084209` used the separately stored grading key and produced the safe receipt. The miss keeps the architecture gate closed for this pilot. The examples are invented, and the earlier publisher benchmark and untouched official test role are separate. Lean verifies that the weakest corner depends on both the interaction and the other three factorial score terms. [Replay instructions](README.md) · [Standard QuaRTz result](../quartz_matched_development/README.md) · [Exact margin theorem](../../../docs/research/QUARTET_MARGIN.md) · [Registered margin diagnostic](MARGIN_DIAGNOSTIC_PROSPECT.md)
