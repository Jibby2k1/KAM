# The visible-code band carries the block-16 intervention effect

A fresh locker-record template tests one frozen Llama 3 8B Instruct checkpoint on 128 four-view families. The two code words remain visible while the two worlds exchange their assignments to the lockers. Both queries ask for a code from the same displayed menu. At the input to block 16, the active write copies a selected set of earlier rows from the opposite world for the same family and query. The input cue rows and the final readout stay live. The global-sign and width-64-block controls match each realized BF16 row displacement within 5%. [Frozen design](PROTOCOL.md) · [Prior whole-group result](../grouped_llama_relay/RESULT.md)

For each world, subtract the other code's logit from the correct code's logit. Average the reduction in that margin over both worlds and both queries. Positive values measure a shift toward the donor. The intervals below are descriptive paired 95% intervals, resampling whole families within the eight frozen cells.

| Original-mask active write | Physical rows | Shift in logits | Host strict all four | Donor strict all four |
| --- | --- | ---: | ---: | ---: |
| A · question and menu lead | 39–44 | −0.084 [−0.093, −0.074] | 128 / 128 | 0 / 128 |
| B · code menu and turn boundary | 45–50 | 5.398 [5.240, 5.558] | 118 / 128 | 0 / 128 |
| C · assistant header and prefill | 51–56 | 0.204 [0.184, 0.224] | 128 / 128 | 0 / 128 |
| AB | 39–50 | 5.309 [5.148, 5.471] | 121 / 128 | 0 / 128 |
| AC · B omitted | 39–44, 51–56 | 0.138 [0.117, 0.158] | 128 / 128 | 0 / 128 |
| BC | 45–56 | 5.802 [5.649, 5.956] | 113 / 128 | 0 / 128 |
| ABC · all post-query | 39–56 | 5.713 [5.559, 5.868] | 114 / 128 | 0 / 128 |

The isolated B write differs from the full write by −0.315 logits. Adding B when A and C already carry donor state changes the result by 5.575 logits. Only B satisfies both registered 20% equivalence tests. The four adjusted lower bounds on the two equivalence margins are 0.758, 1.393, 1.222 and 0.943 logits. The adjusted lower bounds for B against its two shams are 4.847 and 4.849. B clears the same gate on both queries.

The largest magnitude among the four mean interaction contrasts is BC at +0.199 logits. All four miss the one-logit point floor for the sham-specific nonadditivity claim. The distributed-insufficiency gate also fails because B alone produces a near-full shift. These decisions apply to the registered band treatments. They leave per-family additivity open.

The full write shifts **11.995 [11.767, 12.224]** logits under the direct-cue cut. The same write under the original mask shifts 5.713. The difference is **6.282 [6.143, 6.418]**, with an adjusted one-sided lower bound of 6.051. Under the cut 67/128 families follow the donor in all four views, compared with 0/128 under the original mask. The cut result concerns the full write. Band B was not intervened on separately under the cut.

The unedited stock model selects both correct codes in both worlds on every family under each mask. Its exact unrestricted next-token success across all four views is 0/128. This study localizes sensitivity to one six-row interchange in restricted code selection. It leaves individual rows, heads, natural mediation shares, other checkpoints and open generation unresolved.

## Verification

HiPerGator commissioning job **53948106** and assessment job **53948461** completed on one RTX PRO 6000 each. Commissioning cleared the 48/64 floor with 64/64. Assessment retained all 128 families, all 26 arms and every registered comparison. The 9,216 eligible row-hosts passed each sham gate with zero zero-dose host rows. Both-mask native state bits and common-row BF16 writes agree. The grade uses 65,536 shared bootstrap draws and 76 registered one-sided bounds. The study used the forced-MATH BF16 backend with the model, position and numerical controls frozen.

[Commissioning aggregate](receipts/commissioning-grade.safe.json) · [Assessment aggregate, all arms and bounds](receipts/assessment-grade.safe.json) · [Assessment technical checks](receipts/assessment-technical.safe.json) · [Score seal](receipts/assessment-score.safe.json)

Run `python3 verify_receipts.py` to check public artifact identities and arithmetic. The archived compact score commitment is in the sealed receipts. Compact scores and grading keys remain in the study's owner custody.
