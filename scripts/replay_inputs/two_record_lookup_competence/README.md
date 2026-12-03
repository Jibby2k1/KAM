# Two-record lookup in a frozen Llama reader

Each of 64 generated families holds two code tokens, the requested drawer, the candidate menu and the full token multiset fixed. The two worlds exchange only the tokens at the two record-code positions. The correct code changes with the assignment. Requested drawer, presentation order and menu order are balanced independently across eight cells. [Exact source and independent oracle checks](../two_record_lookup_source/README.md)

| Frozen result | World 0 | World 1 | Both worlds |
| --- | ---: | ---: | ---: |
| Strict true code above other code | 64/64 | 64/64 | **64/64** |
| Exact unrestricted first token | 0/64 | 0/64 | 0/64 |
| Mean true-minus-other logit margin | +9.6621 | +9.5481 | +8.4121 mean smaller margin |
| Mean two-code conditional NLL | 0.000569 | 0.000767 | |
| Mean unrestricted NLL | 6.259513 | 6.144731 | |

Untouched Llama 3 8B Instruct passes the registered 48/64 paired floor. All eight cells yield 8/8, and the fixed truth-orientation shuffle yields 32/64. A score that depends only on the token multiset or a fixed menu slot gives zero complete pairs. A fixed-record-position rule solves exactly half the pairs by design. The result demonstrates selection of the requested code by the unedited readout on the generated source. Its scope is the fixed two-code comparison, with unrestricted outcomes shown separately. No attention intervention or companion query ran in this experiment.

Blinded Joel GPU job **53926921** and separate UF DSI CPU grading job **53927606** completed. Numeric token order, full logit seal and labels were checked separately. The CPU grade verifies the label against the candidate menu and the exact addressed record for all 128 prompts. Only the aggregate is public. [Fixed protocol](PROSPECTIVE_E558.md) · [Aggregate decision and score seal digest](calibration-decision.safe.json)
