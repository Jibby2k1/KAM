# Address supervision on independent versioned software manuals

The versioned manuals check asks two distinct questions. Can the full address-supervised model predict new technical text better than its matched controls? Do the [native training-route effects](../RESULT.md) replicate on the same new text? We scored the same final 8.39M-target checkpoints from all four gradient routes and the original controls. No manual text entered training.

The holdout contains eight documents and **12,288 targets per project**. The source commits, release names, and allowlisted paths are in the [roster](ROSTER.tsv). All scored preceding 32-token prefixes passed an exact screen against **82,236,288** input offsets in the earlier tapes. An additional version stratum contains **609 CPython** and **431 Julia** targets whose preceding 32-token sequences are absent from the older project snapshot. This measures exact context novelty within the rosters. The markup and code examples remain in the text, and all four gradient routes see the same positions. [Data protocol](PROTOCOL.md)

| Frozen model | CPython perplexity | Julia perplexity |
| --- | ---: | ---: |
| Correct labels, both training paths | 139.82 | 203.86 |
| Original dot | 144.52 | 206.77 |
| Age-shifted labels | 144.27 | 206.98 |
| Wider lexical | 140.93 | 207.57 |
| Dense 256 | 3,019.67 | 2,202.76 |
| Dense 1,023 | 3,191.38 | 2,383.26 |
| Correct labels, key path only | **139.08** | **199.27** |
| Correct labels, query path only | 139.92 | 203.37 |
| Correct labels, neither shared path | 142.28 | 206.35 |

## The original training effect transfers under the registered document rule

| Project | Control | Full NLL gain | Document interval | Document-and-seed interval | Extra eligible recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| CPython | Dot | 0.03307 | [0.02458, 0.04016] | [0.01071, 0.05545] | 5.21 pp |
| CPython | Shifted labels | 0.03129 | [0.02248, 0.04069] | [0.01901, 0.04617] | 7.64 pp |
| Julia | Dot | 0.01420 | [0.00501, 0.02509] | [−0.04615, 0.06082] | 6.24 pp |
| Julia | Shifted labels | 0.01517 | [0.00386, 0.02586] | [−0.02391, 0.05445] | 9.39 pp |

All four primary comparisons clear the registered document-level likelihood and recovery criteria. The Julia likelihood intervals include zero when resampling training seeds as well as documents. The full supervised model also has lower mean perplexity than wider lexical in both projects, with joint intervals spanning zero for those two contrasts. The large dense-control gaps belong to this small model and data regime.

## The separate route mechanism remains source-dependent

The key path's bypassed NLL gain is **0.04483 [−0.03928, 0.09944]** on CPython and **0.02493 [−0.02321, 0.09531]** on Julia using joint intervals. It passes the registered CPython rule, but only one Julia seed improves. The query main effect is negative in both panels and clears neither replication rule. On Julia its bypassed-NLL difference is **−0.03070 [−0.04436, −0.01813]**. These are factorial averages across the other path's states.

Key-only has the lowest observed perplexity in both project collections. That comparison includes the effects of training all its components together. The two independent main-effect decisions establish neither route as a replicated mechanism across both projects. The version-novel strata remain descriptive because they contain relatively few targets.

The [locked comparison](SCORE_PROTOCOL.md) and [aggregate tables](summary.json) cover the complete data, seal, and GPU score jobs 54421409, 54421641, and 54421642. The [figure script](plot.py) reads the aggregate. Manual texts and per-document model receipts remain private.
