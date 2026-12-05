# Split the layer-16 complement of the Texas answer token

In the completed crossed-state Texas test, switching the final `Answer:` colon alone moves the mean donor margin by **+4.669 logits**, without an exact two-way donor answer on any pair. The rest of the state, with that colon fixed at stock, moves the margin by **+18.125** of the **+24.347 logits** from the full early intervention. The complement is everything from the beginning of the prompt through the preceding token. This repeated-cohort diagnostic distinguishes its prompt-side component from the six immediately prior assistant tokens at a fixed late cut. [Completed crossed-state study](../propagation_native/RESULT.md)

## Fixed partition and experimental unit

Use the exact same 24 propagation counties and all 864 registered target-changing same-menu edges. Each edge contributes both fixed recipient directions and the layer-8 target and changed-nontarget literal donor swaps. The repeated role and selected question follow the earlier observed result. It does not independently confirm generalization. Leave the earlier reserved confirmation and all unused source candidates in their existing roles. No checkpoint is fit or altered for this study.

Keep the colon's residual state word for word from the same recipient's stock forward after decoder block 16. Compare two disjoint regions of the rest of this complete native residual state.

- **Prompt region \(P\)** includes the beginning through the exact last numeric token of menu option C, inclusive.
- **Assistant bridge \(B\)** contains the five fixed assistant wrapper tokens after the menu and the exact `Answer` token immediately before the colon. Require the source frozen tokenizer and exact six-token span on all eligible views.

Starting with the stock recipient and each earlier layer-8 edit, independently select the stock or early-edited represented residual for \(P\) and \(B\). Use the exact same in-place token coordinates, position IDs, physical layout, masks, dtype, suffix and head as the prior study. The frozen prompt tokens seen by the reader are identical across corners. Only the safe aggregate leaves the owner-side analysis.

The independent region bits \(i,j\in\{0,1\}\) encode \(P,B\), respectively. Recompute all four outcomes. Their endpoints \((0,0)\) and \((1,1)\) must reproduce the previous stock corner `00` and previous colon-restored corner `01` for each exact recipient and early lane in the three archived native BF16 choice words and unrestricted top token. The predecessor archive retained these scalar comparisons. In the new worker additionally require bitwise whole-vocabulary agreement between current unmodified stock and injected \((0,0)\), and verify exact region-wise issue words and unmodified colon on every crossed forward. Skip no word-identical region. A region with zero displacement must reproduce the appropriate identical-corner outputs. Require successful synthetic contiguous-cut fixtures and a complete accepted native shard set before grading. Grading happens in the assigned owner role after the blind workers are sealed.

## Readout and repeated-role inference

For each case, direction and early lane, \(f_{ij}\) is the donor-minus-host letter logit margin in promoted native precision. Averaging occurs over the two mirrored directions, then all 36 edges for a county, then counties with equal weight per printed row. Define the stock-context prompt and bridge gains
\[
p=f_{10}-f_{00},\qquad b=f_{01}-f_{00},
\]
and their contributions when the other region has the early edit
\[
p'=f_{11}-f_{01},\qquad b'=f_{11}-f_{10}.
\]
The interaction is \(J=p'-p=b'-b\). Subscripts \(T\) and \(G\) distinguish the target-row and generic changed-row source interventions.

Use the same within-row whole-county resampling as the previous work, 20,000 PCG64 draws with seed 914039. Compute one simultaneous 95% max-absolute centered interval family over eight same-unit effects \(p_T,b_T,p'_T,b'_T,J_T,p_T-p_G,b_T-b_G,J_T-J_G\). Preserve all four corners, both directions and both lanes jointly on resampling. The denominator stays 864 even when exact choices or directions disagree. Report the two signed directions and printed-row strata descriptively. Retain the previously published equal-target lane as a separate reference. It is outside the new target-changing contrast.

A stock-context contribution is supported when its target-lane point mean is at least **+0.25** logits with lower interval endpoint above zero, and the same criteria hold versus the generic early swap. Its stand-alone margin effect reproduces the whole complement within **0.25 logits** only if the simultaneous interval for the omitted region's conditional contribution lies wholly inside \((-0.25,+0.25)\). Report both conditions for both regions. A positive or negative interaction requires \(|J_T|\ge0.25\) and a simultaneous interval entirely on that side of zero. Report its comparison with the generic lane without treating cancellation as equivalence. Decisions concern the already observed assay and intervention.

Report margins and exact unrestricted-and-strict two-way host/donor outcomes for all four corners. The primary choice denominator is all 864 pairs. Also report exact donor switches among the **518** previously established full early switches as a descriptive, shared denominator, and how many of the previously observed colon-restored donor choices each region reproduces. Separate ties and alternative winners. Measure original layer-8 displacement and both late region norms and changed-token counts. Actual size and causal position differ between the regions. These data can localize how a late hybrid transports the early edit, and are insufficient by themselves to establish that an ordinary model forward uses a sparse or unique mechanism. A later claim about concentration requires separate fixed-budget and represented-dose controls.
