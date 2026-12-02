# Frozen FinQA reader and matched operand edit

All 230 source-qualified arithmetic cases are held in the same full official FinQA split already used for the source sensitivity. Each triplet gives the reader the same question, support-row identities, ordering and token count. One view changes an actual operand and thus the author answer. Another uses a same-row sham with unchanged author answer. Both edits change exactly one tokenizer position. The reader runs untouched Meta-Llama-3-8B-Instruct, BF16, greedy, on HPG RTX PRO 6000. It sees only the input token arrays and opaque row IDs. [Source qualification](../finqa_operand_capacity/README.md) · [Frozen reader protocol](reader-v1/PROSPECTIVE_E436.md)

| Registered endpoint | Original | Edited operand | Same-row sham |
| --- | ---: | ---: | ---: |
| Admitted views | 230 | 230 | 230 |
| Parses the required program grammar | 0 | 0 | 0 |
| Author execution correct | 0 | 0 | 0 |

The registered task metric is zero for all 690 completions. **663 reach the 96-token cap** and 27 reach EOS. The changed-versus-stale endpoint misses the gate, with 0.00 [0.00, 0.00] points because neither comparison has a valid program. This is a readout failure under the exact registered renderer and parser. It leaves evidence use unidentified. A separate label-blind format audit finds internal strict JSON arrays in **457/690** outputs. All have preceding text, 450 also have trailing text, and zero first arrays pass the registered single four-operation binary syntax. Thus stripping surrounding prose would still yield no programs in the registered executable scope. The diagnostic reads no owner key and changes no original score. [Aggregate syntax audit](receipts/shape-audit.safe.json) · [Blind audit replay](shape-audit-v1/GUIDE_SHAPE_E447.md) [Safe full owner grade](receipts/owner-grade.safe.json)

HPG CPU job `53878686` verifies all backbone hashes in 24 seconds. GPU job `53883097` completes in 154 seconds of Slurm wall time. Its synchronized generation measures **114.82 seconds** across 45 batches and model load measures **23.07 seconds**. Peak allocated and reserved memory are **18.15 GB** and **18.87 GB**. These are application-scope clocks for the 690 fixed prompts. [Backbone lock](receipts/frozen-model.safe.json) · [Blind generation seal](receipts/predictions-seal.safe.json) · [Independent grader](owner-grade-v1/HANDOFF_GRADE_E436.md)

The separate finite-grammar decoder produces valid JSON in every view and reaches an executable program in 51. The correctly executed changed-versus-stale effect is 1.74 points, below the five-point gate. [Matched constrained readout](../finqa_operand_constrained_reader/README.md)
