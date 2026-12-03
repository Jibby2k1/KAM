# Can full Flash follow a changed WikiSQL fact?

The earlier 2Wiki oracle allowed the sparse reader to reach the correct block and copy its values from Flash. Answer recovery stayed low, and full Flash itself answered only 25.26% correctly in both option orders. This follow-up first measures whether the same frozen Flash backbone reads a verified fact reliably. [Earlier oracle study](ORACLE_ADDRESS_VALUE_PATH.md#matched-hpg-results)

Use 48 disjoint WikiSQL held groups. The complete original table supplies the factual world. A changed world replaces the answer cell with an authentic value from another row of the same column. A sham world edits a different, nonselected cell by the same number of tokens. Two independent SQL executions verify the expected answer changes only under the target edit. Each world keeps the question and both options fixed and is shown in both orders. [Exact source qualification](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/README.md)

Score the original table and an oracle view containing only the original column headers and selected row. Each gets a short control and an 8,192-token layout. The 8K layouts add pretokenized newlines, place the answer edit at position 4096, and display the original question and choices at the end. Gold-row factual and sham prompts are identical because the nonselected sham row has been removed. The full table retains the sham edit and its genuine specificity control. The original source's answer-frequency heuristic can solve both factual and changed worlds on three of 48 cases. [Frozen gate, metrics, and interventions](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/NATIVE_FLASH_PROTOCOL.md)

## Gold evidence and the 8K layout

Each result uses the same 48 cases and the same three frozen endpoint-only Llama 3 8B Instruct fits. Full Flash replaces the backbone shortlist. The fitted sparse residual adapters remain active. A strict success requires correct answers in both factual orders and both changed orders.

| Input | Strict fact-swap follow | 95% paired interval | Per-seed successes out of 48 | Two-option NLL ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original short gold row | 112/144 (77.78%) | [67.36%, 86.81%] | 40, 40, 32 | 0.19110 |
| Original short full table | 102/144 (70.83%) | [59.03%, 81.94%] | 37, 35, 30 | 0.27650 |
| Newline-padded 8K gold row | 0/144 | [0%, 0%] | 0, 0, 0 | 0.75365 |
| Newline-padded 8K full table | 0/144 | [0%, 0%] | 0, 0, 0 | 0.73928 |

On the original full table, Flash stayed correct in both sham orders on all 116 question–seed pairs with both factual orders correct. All 102 strict fact-swap successes also passed the same-answer sham. Both 8K layouts stopped at the preregistered competence check. Their all-zero bootstrap intervals describe this observed roster and fixed fit set. [Flash score and decision receipt](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/competence.safe.json) · [Exact layout commitments](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/layout.safe.json)

The exploratory mirror diagnostic splits raw B-minus-A logits \(m_0,m_1\) into a common term \(b=(m_0+m_1)/2\) and an answer term \(q=s(m_0-m_1)/2\), where \(s\) is positive when B is correct in the first order. Both orders are correct exactly when \(q>|b|\). For the gold row, the median absolute answer term fell from 2.391 logits to 0.016, while the median absolute common term moved from 0.512 to 0.672. A score that cancels the common term still follows just 7/144 gold-row fact swaps at 8K, compared with 135/144 on the short prompts. The failure combines weak answer sensitivity and a common option preference. Sequence length, evidence position and repeated newline tokens vary together in this layout. [Mirror diagnostic and counts](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/mirror.safe.json)

HPG Flash jobs 54028856, 54028028_1 and 54028028_2 and reducer 54028029 completed. An initial seed-731201 launch stopped on a mistyped checkpoint fingerprint before reading model outcomes. The successful retry verified the same archived weights. The study used zero Bala GPUs.

## Compact confirmation on the same pairs

The compact repeat retains all 48 source groups and every original token. Nineteen cases already met the geometry rules and stayed byte-exact. The others received only the minimum separator insertions needed by the registered geometry search. The resulting lengths span 513–3,751 tokens, with zero to 323 added tokens. The target and source-sham edits occupy separate optional blocks and every case has at least five disjoint background blocks. [Compact protocol](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/COMPACT_FLASH_PROTOCOL.md) · [Geometry commitments](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short.safe.json)

Full Flash followed **104 of 144** compact fact swaps in both orders, **72.22% [61.11%, 82.64%]**. The three fits followed 34, 37 and 33 of 48. All 104 strict successes preserved the same answer after the sham. The compact exact-layout competence check passed. HPG GPU jobs 54032481–54032483 and CPU reducer 54032484 completed. [Compact competence receipt](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short_competence.safe.json)

The first native replay admitted a common subset of **28** cases across all three fits. The remaining cases had at least one head with no unused matched background block. On the matched subset, Flash followed **56/84**, protected and the oracle address each **40/84**, and each value swap **39/84**. The supplied address raised the signed answer margin by **+0.00307 logits [0.00037, 0.00577]** over the background address and kept the strict follow count at 40. The gold and matched background value swaps tied on strict follow, with a signed-margin difference of **+0.00112 logits [−0.00107, +0.00363]**. Exact Flash, protected and same-slot self-replays passed. GPU jobs 54034202–54034204 and CPU reducer 54034205 completed. [First matched replay receipt](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short_partial_intervention.safe.json)

Counting physical availability before reading any answer outcomes led to a stricter compact geometry. An eight-block read pins three anchors. Six eligible background blocks guarantee an unused foil even when all five optional slots are taken. The revised layout also ensures the oracle route retains at least one eligible foil for a value swap. The original compact prompt is byte-exact for 23 cases. The other 25 gain two to 128 neutral separator tokens before the original question. All source tokens and both edit locations remain fixed. [Full-roster procedure](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/COMPACT_FLASH_PROTOCOL.md#full-roster-route-feasibility-correction) · [Stricter geometry receipt](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short_strict.safe.json)

## Matched oracle results on all 48 pairs

The revised prompts span 577–3,751 tokens. On these exact inputs, full Flash followed **106/144 (73.61%)** [61.81%, 84.03%], with 36, 37 and 33 successes across the three fits. All 106 also passed the native sham. Flash passed the registered criterion and regenerated the same answer margins under the intervention runner. All 48 cases admitted both matched controls in every seed. Exact protected baselines and all same-slot self swaps also passed. [Full-roster Flash check](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short_strict_competence.safe.json) · [Matched aggregate](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/short_strict_intervention.safe.json)

| Read | Fact swap follows in both orders | All six judgments correct | Two-option NLL ↓ |
| --- | ---: | ---: | ---: |
| Full Flash | 106/144 (73.61%) | 106/144 | 0.25572 |
| Stock protected | 86/144 (59.72%) | 85/144 | 0.35420 |
| Matched background address | 87/144 (60.42%) | 86/144 | 0.35447 |
| Oracle answer-cell address | 87/144 (60.42%) | 86/144 | 0.35384 |
| Oracle address + Flash answer-cell block values | 87/144 (60.42%) | 86/144 | 0.35452 |
| Oracle address + Flash background block values | 86/144 (59.72%) | 85/144 | 0.35430 |

The correct address gained one strict success over stock protected (**+0.69 points [0.00, +2.08]**) and tied the matched background address. The correct address still improved the average signed margin over that control by **+0.00304 logits [+0.00074, +0.00541]**. The two address edits changed the same 19.16 heads per mirrored pair on average, with mean write changes of 0.00387 and 0.00389 in L2.

The evidence value swap kept the strict count at 87 and moved the mean signed margin against the correct answer by **−0.00301 logits [−0.00534, −0.00068]** relative to address alone. It gained one strict success over the background value swap (**+0.69 points [0.00, +2.08]**). The paired mean value margin over background was **−0.00097 logits [−0.00265, +0.00078]**. Both value edits were matched on all 64 mirrored head rows. They changed approximately 63 of those writes with comparable mean L2 changes of 0.00113 and 0.00120.

Full Flash followed 20 more swaps than stock protected across the fixed fits. Adding the evidence block and importing its Flash values at the layer-24 terminal read recovered one strict swap. This isolates the limits of a single late intervention on structured lookup with a competent Flash reference. The high-signal short layouts and the failed newline-padded layouts represent separate context conditions. HPG GPU jobs 54035587–54035589 and reducer 54036801 completed. The study used zero Bala GPUs.
