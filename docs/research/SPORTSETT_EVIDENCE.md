# Do frozen readers use game statistics to predict native recaps?

SportSett pairs human-written basketball recaps with box scores. On 400 opened 2017 validation games, 113 meet a conservative token-level rule for explicit player and points mentions. The points value must be unique in the supplied player-points table and cannot already occur before the target in the recap. Four format canaries precede 48 hash-selected games. The masks replace only the numeric tokens for either the linked points cell or a different player's points cell with a different value of the same width. All continuation IDs and outside-mask token positions are identical. Each endpoint scores 48 linked tokens and 18,494 recap tokens. Pair games across three frozen reader endpoints. [SportSett paper](https://aclanthology.org/2020.intellang-1.4/) · [Admission counts and hashes](SPORTSETT_EVIDENCE_ADMISSION.json)

| Paired negative log likelihood difference, nats per token | Protected | Flash |
| --- | ---: | ---: |
| Recap-only minus full table, linked | 2.513 [2.174, 2.923] | 2.509 [2.169, 2.920] |
| Linked-cell mask minus matched sham, linked | 3.318 [2.999, 3.660] | 3.295 [2.979, 3.630] |
| Linked-cell mask minus matched sham, other | −0.0075 [−0.0089, −0.0061] | −0.0070 [−0.0084, −0.0055] |
| Recap-only minus full table, all recap tokens | 0.108 [0.099, 0.118] | 0.112 [0.103, 0.121] |

Both readers pass the prespecified development gates. Removing the linked cell has a much larger effect on its exact numeric mention than on ordinary recap tokens. This identifies a second domain where the frozen readers use supplied numerical evidence. The selected points mentions support a causal comparison across paired inputs. No weights were fitted on this source, and the held 2018 season remains unopened. [Per-seed effects and paired bootstrap](SPORTSETT_EVIDENCE_RESULTS.json)

A separate prefix-only audit counts all times a complete player name and scoring phrase appear before the next prediction. Of 445 triggers, 306 lead to an explicit points mention matching the box score. A “scored” rule alone fires 18 times and matches 7. A predictive policy needs to distinguish these candidates before it sees the number or unit. [Trigger denominators](SPORTSETT_PREFIX_AUDIT.json)
