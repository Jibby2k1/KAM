# Headers restore distinctions that frozen E5 rarely uses for reciprocal ranking

Across **263** original-train project-held FEVEROUS claim pairs, each request ranks one unchanged claim against the same complete, ordered cell bank. The three visible inputs are bare values, correctly attached row and column headings, and headings reassigned between cells with the same value, type and anchor-presence pattern. The reassignment maximizes movement within those groups while preserving the exact contextual document and score multisets. It moves actual encoder tokens in 155 tables, above the registered floor of 79. [Frozen study](PROTOCOL.md) · [Exact sham permutation proof](../header_bundle_rotation_lean/README.md) · [Source qualification](../contextual_feverous_source/RESULT.md)

| Scorer and representation | Strict reciprocal ordering | Both complete at five | Both complete at 25 |
| --- | ---: | ---: | ---: |
| E5 bare | 13 / 263 | 11 / 263 | 122 / 263 |
| E5 reassigned headings | 14 / 263 | 14 / 263 | 133 / 263 |
| E5 correctly attached headings | 14 / 263 | 15 / 263 | 137 / 263 |
| BM25 bare | 17 / 263 | 18 / 263 | 137 / 263 |
| BM25 reassigned headings | 20 / 263 | 25 / 263 | 137 / 263 |
| BM25 correctly attached headings | 22 / 263 | 26 / 263 | 140 / 263 |
| Query-blind cell type and position | 0 / 263 | 1 / 263 | 128 / 263 |

Strict requires every selected exclusive on each side to beat every opposing exclusive for its own claim, with ties failing. Completion requires a whole original evidence alternative for each claim. The physical table and stable ordinal tie rule are identical across arms.

E5 gains **+0.38 [−1.90, +3.04] percentage points** strict over bare and **0.00 [−1.14, +1.14]** over reassignment. Both comparisons miss their registered +5 and +3 point strict thresholds. Both complete-at-five safeguards pass. Complete-at-25 rises **+5.70 [+1.52, +9.89]** points over bare and **+1.52 [+0.38, +3.04]** over reassignment. These are descriptive paired intervals and a different operating point. BM25 likewise gains more complete support than strict reciprocal ordering, with no preregistered decision assigned to its outcomes.

The E5 tokenizer makes opposing required cells identical in 11 bare pairs. Correctly attached headings remove every one of those collisions. In that exact 11-pair stratum, E5 succeeds on strict ranking in one pair under true headings and zero under reassignment or bare text. Across all 263 pairs, arbitrary atom-constant scores have a complete-at-five ceiling of 152 under bare and 163 under contextual inputs, versus observed counts of 11 and 15. The cardinality-only ceiling is also 163. Removing a structural ambiguity opens a possible ordering. The fitted or frozen score still needs to prefer it.

The frozen single-GPU scorer completed as HPG **53951454** on an RTX PRO 6000. It independently verified its exact canonical token schedule and score reuse for the sham. The owner reproduces the lexical scores and atomic bounds before the labeled aggregate is released. No project fit, tune or publisher blind test was opened. The source reflects recorded history exclusions. [Full grade and every paired contrast](receipts/held-grade.safe.json) · [GPU score receipt](receipts/e5-scores.safe.json) · [Encoder replay](ENCODER_ABI_E637.md)
