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
