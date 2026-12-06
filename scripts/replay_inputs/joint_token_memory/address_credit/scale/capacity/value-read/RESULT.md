# The technical read advantage concentrates on changed hits

On lexical misses where the target occurs more than once in the legal past, the geometric-read advantage on Rust and Go mostly comes from targets that only one model retrieves. The correct-label model and the NLL-only dot control use identical inference architecture. The analysis swaps each model’s total correct-token vote mass while holding the receiving gate, body probability and lexical probability fixed. It averages both orders of swapping the vote and the environment.

| Technical source | Width | Shared-hit vote contribution vs FineWeb-Edu | Net changed-hit vote contribution vs FineWeb-Edu | Changed minus shared, central 95% interval |
|---|---:|---:|---:|---:|
| Rust | 192 | −0.00056 | 0.09350 | 0.09406 [0.05808, 0.13664] |
| Rust | 288 | 0.00021 | 0.08974 | 0.08953 [0.04791, 0.13329] |
| Go | 192 | 0.00911 | 0.14181 | 0.13270 [0.08367, 0.19075] |
| Go | 288 | 0.00338 | 0.13512 | 0.13173 [0.07112, 0.21066] |

The unit is nats per repeated-occurrence lexical miss. Each seed contributes 92,527 such targets in FineWeb-Edu, 4,097 in Rust and 4,552 in Go. The comparisons subtract the corresponding FineWeb-Edu effects at the same width. All four pass the frozen changed-hit criterion. Central intervals reweight source groups independently and pair all three seeds across sources.

A changed hit can help or hurt. The correct-label model gains some tokens that dot misses and loses some that dot retrieves. On FineWeb-Edu width 192, those two terms are +0.07518 and −0.07490 nats per repeated-occurrence lexical miss. They nearly cancel. On Rust at the same width, they are +0.29457 and −0.20078. The larger technical effect does not require a larger increase in the number of hits. The width-192 net hit-rate gains are about 10.0 points on FineWeb-Edu and 7.5 on Rust.

As an exploratory descriptive check, write each gained- or lost-hit contribution as its event rate times its mean effect per event. Averaging the two product replacement orders attributes −0.004 to −0.028 nats per repeated target to the change in event rates and +0.114 to +0.156 to the change in mean effects per event across the four comparisons. This arithmetic uses different sets of hit events on each source. It does not identify a causal effect of a source label or a deployed importance score.

The target-mass edit holds the selected addresses fixed. At fixed gate and cap, the change in target probability is their product times the change in vote mass. A move between incorrect tokens with the same correct mass gives an exact target-probability sham. The numerical replay verifies this control and restoration. It also reports threshold crossings and edit effects with the full source denominators retained in the aggregate.

All six HPG scorers in 54434646 reproduced the original counts and exact intact, body and lexical losses by group. These are opened evaluation sources and small from-scratch checkpoints. The scalar vote intervention does not exchange individual addresses or hidden states, and the three sources do not establish an architecture-level or genre-level effect.

- [Frozen protocol](PROTOCOL.md)
- [Aggregate results and diagnostic counts](summary.json)
- [Checked probability identity](VoteReplay.lean) and [axiom audit](VoteReplay.audit)
