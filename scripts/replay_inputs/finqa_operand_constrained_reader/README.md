# Constrained output and operand response on frozen FinQA evidence

The new decoder takes exactly the 690 original prompt token arrays, the same frozen Llama and a finite grammar. It allows an empty JSON array or one registered binary operation on original visible numeric strings and a fixed set of structural constants. The visible numeric menu comes only from the delivered evidence and question. Evidence identities and original owner targets remain unchanged. Because the numeric menu itself changes with an edited operand, this measures a constrained reader with an explicit menu. [Frozen decoder specification](grammar-stage-v1/PROSPECTIVE_GRAMMAR_E447.md) · [Exact original readout](../finqa_operand_reader/README.md)

| Outcome | Original | Edited operand | Same-row sham |
| --- | ---: | ---: | ---: |
| Valid JSON under the grammar, including abstention | 230 | 230 | 230 |
| Empty program | 211 | 212 | 216 |
| Executable single-step program | 19 | 18 | 14 |
| Correct execution for the current view | 5 | 4 | 4 |

Correct operand edits produce **+1.74 [0.42, 3.57] points** against grading the exact same operand-view completions using the stale original target. The registered **+5 point** minimum misses. Sham versus original is **−0.43 [−1.35, 0.00] points** and meets its noninferiority safeguard. Three of 230 triplets execute correctly with the exact role-specific operator and numeric operands. The original reference program is reachable in all three views for **229/230** cases, and the one missing case stays in the denominator. Generation supplies a valid result but mostly chooses to abstain. [Full owner outcomes, reachability and paired intervals](receipts/owner-grade.safe.json)

HiPerGator job `53885243` takes 64 seconds of Slurm wall time, with **20.39 seconds** spent in the 45-batch generation scope. All views terminate with the registered end-of-turn token, with 1,908 generated tokens. This generation policy produces many shorter answers than the original unconstrained reader and has a different cap. [Blinded preflight](receipts/preflight.safe.json) · [GPU score release](receipts/predictions-seal.safe.json) · [Owner grading replay](owner-grade-v1/GRADE_HANDOFF_E447.md)
