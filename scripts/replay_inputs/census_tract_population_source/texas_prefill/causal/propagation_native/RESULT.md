# An answer-prefix state carries part of the early Texas row-edit effect

On **24 fresh Texas counties**, frozen Llama answers **864/864** stock views correctly. A complete layer-8 target-row swap changes both mirrored answers in **518/864** pairs, against **0/864** for the other changed row. Keeping the prompt and early donor fixed, we replay the model from four exact BF16 residual states after layer 16. The final token in the assistant prefix, the colon in `Answer:`, comes from either the stock or the early-edited run. The rest of the residual state independently comes from one of those same runs. Repeat for the earlier final token of menu option C. [Registered protocol](PROSPECT.md) · [Disjoint source and strata](../propagation_source/SOURCE_RESULT.md)

## Both continuous causal contrasts pass

For the donor-minus-host next-token logit margin, \(F_{10}-F_{00}\) measures what copying the one edited token adds to the stock state. \(F_{11}-F_{01}\) measures what the same token adds when the rest of the state carries the early edit. A mirrored estimate averages both signed recipient directions. Each of the six estimates clears the **+0.25 logit** magnitude requirement and has a positive simultaneous lower limit.

| Effect in native logits | Estimate | Simultaneous 95% interval |
| --- | ---: | ---: |
| Edited colon in stock context | +4.66855 | [3.99472, 5.34238] |
| Stock-context colon minus menu | +4.62938 | [3.95554, 5.30321] |
| Stock-context colon from target minus generic early swap | +3.84397 | [3.17014, 4.51780] |
| Edited colon in the edited complementary context | +6.22143 | [5.54759, 6.89526] |
| Edited-context colon minus menu | +5.59133 | [4.91749, 6.26516] |
| Edited-context colon from target minus generic early swap | +5.84578 | [5.17194, 6.51961] |

The common 95% interval uses the maximum centered error across the six estimates in 20,000 paired county bootstrap draws, stratified by printed target row. Both directions, all repeated views and all four corners move with the county. All **864** target-changing pairs contribute to every estimate. The registered causal sufficiency and necessity decisions apply to a shift in the continuous margin under the crossed intervention.

## One token carries part of the effect

Copying the colon into the stock state yields **0/864** complete two-way donor switches. Its mean donor-minus-host margin moves from **−16.04 to −11.37**. After the full early swap, restoring the stock colon returns both original host answers in **61/518** established switches and disrupts both donor choices in **72/518**. Restoring the menu token yields **0/518** and **1/518**, respectively. Exact restoration requires both host letters to be unique winners among the supplied choices and exact unrestricted next tokens. Disruption can include a tie or a move to another choice. On the full 864-pair denominator the corresponding colon counts remain 61 and 72.

With the colon held at stock, the early-edited complement still moves the margin by **+18.13 logits** from stock, versus **+24.35** with the complete early-edited state. The complement comprises every other token and can include multiple pathways. Printed row one establishes **47/216** early switches, and restoring the stock colon recovers both host answers in **32/47** there. Other rows establish more switches and show smaller conditional restoration fractions. Printed rows compare different county groups, so this is a descriptive difference.

The colon and menu masks each copy a single native token. Their mean realized displacement norms are about **3.00** and **4.21**. Native dose, causal position and contextual access differ. The result identifies a contributing token state in this frozen reader, with the exact-choice effect depending on the rest of the state. Inferring a sparse circuit or a KAM-specific advantage requires a separate test.

## Verification

HPG GPU array **54272270**, raw jobs **54272288**, **54272289** and **54272270**, completed on three non-Bala RTX PRO 6000 GPUs. The grade verified **27,648** main forwards, **48** support forwards and **12** exact head reprojections. CPU grade **54273371** authenticated all shards before opening the role's protected orientation. The aggregate's SHA-256 is **eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5**. The earlier reserved confirmation remains sealed. [Exact aggregate and job receipts](propagation-grade-54273371.safe.json) · [Execution and native fidelity](EXECUTION.md) · [Earlier equal-size row intervention](../layer8_replication/native/RESULT.md)

[Course figure](https://www.raulv.dev/KAM/results.html#texas-propagation) · [Figure replay](plot_texas_propagation.py) · [Follow-up partition prospect](../propagation_partition/PROSPECT.md)
