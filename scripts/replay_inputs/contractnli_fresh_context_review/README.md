# Review the fresh symmetric-context ContractNLI pilot

Start with the prospectively qualified publisher training-only rows. Exclude the eight earlier families. Select four fresh hypotheses with one entailment and one contradiction family at matching width for each. Every family contains one publisher witness and two equal-width candidate donors. All three roles received exactly four source-neighbor tokens at each side and passed the original annotation separation and literal qualifier rules. Assign two separately tasked assistant reviewers, with the same underlying assistant family, to independently scrambled and recoded packets. Neither reviewer sees roles, publisher directions, or the other votes. Match their votes only after both complete. Human experts and document-level contextual judgments are outside this screen. [Frozen draw and criteria](plan.json) · [Source geometry](../contractnli_fresh_joint_geometry/README.md)

| Publisher direction | Families | Both reviewers confirm witness | Both reviewers mark both donors irrelevant | All three pass |
| --- | ---: | ---: | ---: | ---: |
| Entailment | 4 | 3 | 3 | 2 |
| Contradiction | 4 | 0 | 2 | 0 |
| Combined | 8 | 3 | 5 | 2 |

Both reviewers marked **12/16** individual donors irrelevant. Their exact tag agreement was **23/24**. Across both reviewers, every contradiction witness was classified as either entailment or relevant but nondecisive, so no contradiction passed the local witness gate. The two passing entailment families support continued development of the audit method. A larger balanced study requires independently qualified contradiction witnesses. This panel and the prior isolated pilot use different families and source rules, so their difference is not a causal estimate of added context. The publisher development and test members remain unopened. [Count-only outcome](../../../results/general_benchmarks_evidence_loss/ld-contractnli-fresh-context-review.json)

The public verifier checks the plan, count-only preparation and geometry verification, and exact aggregate reductions. An independent rerun of the already-published scorer against the restricted sealed votes reproduced the aggregate byte for byte. No excerpts, labels by item, identifiers, opaque code maps, or per-item judgments are in this package.

```sh
python3 -B scripts/replay_inputs/contractnli_fresh_context_review/verify_public.py
```
