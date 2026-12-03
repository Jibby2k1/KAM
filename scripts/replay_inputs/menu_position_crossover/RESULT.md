# The donor effect follows the visible menu across two positions

An equal-width neutral instruction and a seven-token code menu trade positions in a 68-token locker prompt. The record cues, query, assistant boundary and final readout remain at fixed coordinates. The assessment uses 128 new families, each with two layouts, two menu orders, two queries and two code-assignment worlds. Each active write replaces one pre-block-16 band with opposite-world rows from the same family, layout, menu order and query. The paired shams match the realized BF16 displacement of that specific write. [Frozen design](PROTOCOL.md) · [Previous six-row localization](../localized_llama_relay/RESULT.md)

| Prompt layout | Earlier band write | Later band write | Menu minus neutral |
| --- | ---: | ---: | ---: |
| Menu earlier | 7.316 | 0.007 | 7.310 [7.120, 7.499] |
| Menu later | 0.030 | 8.846 | 8.816 [8.578, 9.058] |

Values are mean shifts of the two-code logit margin toward the donor. Brackets show descriptive paired 95% intervals. The mean menu contrast is **8.063 [7.852, 8.275]** logits with a corrected lower bound of **7.774**. The layout-specific adjusted lower bounds are 7.046 and 8.489. The separately defined average early-position advantage is **−0.753 [−0.800, −0.707]** logits, so sensitivity varies with position even as the larger shift follows the menu. Both menu cells beat both norm-matched shams, and both requested drawers separately clear the registered menu decision. The stationary-position tests do not pass.

The mean represented row displacement is 2.469 and 2.423 for menu-occupied bands, and 0.533 and 0.529 for neutral bands. The experiment matches active and sham dose within each of those four conditions. The cross-layout content contrast can depend on native displacement size or direction and on the changed causal context. An equal-dose experiment can test direction more directly. The effect is scoped to a seven-row write under one stock Llama checkpoint and the declared two-code readout.

The stock model succeeds on all 2,048 unedited views. Both sham audits pass on 28,672 eligible row-hosts per sham. In commissioning, job **53950364** stopped before model load because the shared filesystem inherited a directory bit that did not satisfy the exact mode check. Correcting the directory bit and using the unchanged packet, job **53950748** passes on 64/64 complete commissioning families. Separate assessment job **53951115** completes on one RTX PRO 6000 and the owner grade authenticates the complete compact input before local keys. [Assessment and all 17 comparisons](receipts/assessment-grade.safe.json) · [Commissioning aggregate](receipts/commissioning-grade.safe.json) · [Physical checks](receipts/assessment-technical.safe.json)
