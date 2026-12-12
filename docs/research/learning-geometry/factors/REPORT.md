# The fixed control learned at different speeds

[Frozen comparison](PROTOCOL.md) · [Original direct-supervision pilot](../supervision/REPORT.md)

The preregistered control gate failed for both query types. At 64 steps seed 8411 reproduced 64/64 fresh quartets while seed 8412 scored 0/64, including zero completions on the 128 training quartets. Both reached 64/64 at 256 steps. The design required at least 95% in both seeds at both times. No registered factor classification is warranted. We stopped without replacing the seed or changing the checkpoint.

## Descriptive results at 256 steps

Each entry gives complete test quartets out of 64 for seeds 8411 and 8412, in order.

| Single change | Dot | Norm-restored SiLU |
|---|---|---|
| Fixed control B | 64, 64 | 64, 64 |
| Moving slots P | 64, 64 | 64, 64 |
| Larger active vocabulary V | 57, 54 | 47, 39 |
| Ordinary supervision L | 59, 64 | 64, 64 |

Vocabulary showed the largest endpoint drop. Training scores were also lower at 113 and 113 of 128 for dot and 96 and 80 for SiLU. Eight disjoint cue/value tuples replaced one, reducing repetition per tuple eightfold. This cannot separate vocabulary breadth from exposure. All tuples occur in training. Moving positions preserves local markers and the ordering of the two slots before edits. Ordinary supervision adds unit-weight next-token loss while retaining repeated synthetic training. No single change reproduced the earlier total failure at this endpoint. Combinations remain untested.

[Figure](response.svg) and [scores](scores.csv) include fixed-seed paired row uncertainty. The 4,000 bootstrap draws describe sensitivity to these synthetic rows only. D is the signed four-view logit interaction and E subtracts the nearby sham interaction. Strict completion requires all four signs. These are constructed targets, with no natural accuracy claim.

A [separate six-seed test](../exposure/REPORT.md) varied repetition and symbol count together under a new, fixed endpoint. Its outcome leaves the failed control decision above unchanged.
