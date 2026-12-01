# DROP literal-yardage source capacity

This source-only scout asks whether the official labeled DROP development release supplies enough naturally authored, explicit yardage-comparison questions for an operand-location test. The registered question patterns require a subtraction direction and two distinct literal quantity clauses, each with one role cue unique across the passage. Both roles must be structurally anchored before gold is used to audit the resulting arithmetic. Two structurally plausible same-unit sham clauses are also required. [Frozen eligibility rules](protocol.json) · [Author paper](https://aclanthology.org/N19-1246/) · [Official publisher release](https://github.com/allenai/allennlp-website/blob/master/drop.html)

| Structural count | Development reserve | Putative confirmation reserve |
| --- | ---: | ---: |
| Source components in the fixed hash roster | 64 | 192 |
| Questions screened | 1,129 | 3,156 |
| Explicit comparative wording | 8 | 23 |
| Auditable two-clause structures with gold and shams | 0 | 0 |
| Required qualified source components | 24 | 128 |

The structural floor missed. Of 31 wording matches, 27 lacked unique literal role anchors and two had fewer than two single-quantity clauses. For the remaining two, one literal difference disagreed with the reference and one missed the consensus numeric rule. The original release provided 582 passage records, which merged to 579 components, with three exact-text joins. The checked title and page-identity fields were absent. Cross-benchmark exclusion and human validation were contingent on the structural gate. The result applies to the frozen scope and leaves broader DROP task capacity open. It has no reader quality or generalization endpoint. [Count-only aggregate](aggregate.json)

No native evaluation rows, human review packets, model prompts or scores were produced. The publisher-hidden test was never opened. Had source capacity passed, at least 304 independent review judgments would have been required for the proposed 24 + 128 groups.

## Replay

Run the aggregate verifier from any path. For fresh source reproduction, use the publisher’s [DROP artifact](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip) and keep it outside the repository. The exact source accepts only the registered archive SHA-256 and opens only its labeled development member. Python 3.11 standard library is sufficient.

```sh
package=scripts/replay_inputs/drop_literal_operand_capacity
python3.11 -B "$package/verify_public.py"
python3.11 -B "$package/scout.py" --archive "$DROP_ZIP" --output "$OUT"
cmp "$package/aggregate.json" "$OUT"
```

The copied-source replay reproduced the aggregate byte for byte. The repository contains the count summary, exact source, and generated tests. [Replay receipt](independent-verification.json)
