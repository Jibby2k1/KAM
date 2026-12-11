# Same token, different contextual occurrence

Two positions can carry the same token and have different contextual value vectors. In exact arithmetic, an attention head that sees both positions changes its read by

$$
\Delta \operatorname{read} = (a-b)(y-x),
$$

when the value vectors $x,y$ exchange their positions under attention weights $a,b$. Swapping the weights gives the same expression. Swapping both restores the original read. The summed weight assigned to the token remains $a+b$ in each case. A read can depend only on that summed weight for every allocation precisely when the two values coincide. The identity is per attention read. After one read changes, later query and key states can change too. [Lean proofs](OccurrenceSwap.lean) · [Axiom audit](occurrence-swap-lean.txt)

## Inputs and controls

In the authenticated compact WikiSQL layout, select pairs whose token IDs, age bin, and positions are invariant across the original fact, changed fact, and irrelevant edit worlds. Use one occurrence in the registered evidence block and one in a background block. The background swap uses two additional occurrences of the very same token in the same age bin. An input-only audit finds valid pairs in **31 fitting** and **16 previously opened monitor** families. Fifteen monitor families have their evidence-side anchor within 16 tokens of the gold span. The matched tokens need not themselves contain the answer.

Apply the swaps in layers 9–16 only on question-to-end queries, holding protected block routes fixed throughout the forward pass. Apply a swap only when both positions are available to that query and head. The Flash policy includes both by causality. In protected attention the evidence and background pairs are present together for **46.2%** and **45.5%** of query/head slots. Authenticate all archived answer margins and preserve both option orders. Differences concern contextual occurrences already available under the tested route, while missed occurrences remain outside this intervention.

## Fused replay and the numerical control

Compare mean absolute movement over four signed factual and changed margins per family. Their evidence-minus-background difference is **+0.0191 [0.0046, 0.0362]** logits for Flash and **+0.0132 [0.0011, 0.0290]** for protected attention. Neither reaches the preregistered 0.05-logit minimum. The weakest signed gold margin changes by **+0.0166 [−0.0072, 0.0426]** for Flash and **+0.0078 [−0.0075, 0.0251]** for protected. Strict quartet counts move from **37 to 38 of 48** and **34 to 35 of 48** respectively, counting the three paired seeds. The irrelevant-edit drift is below 0.10 logits.

Permuting both keys and values changes the computed read despite exact real-arithmetic invariance. The terminal margins move by about **0.028 logits** on average under the coupled evidence control. Independently swapping keys and values yields about **0.026–0.030 logits** mean absolute disagreement. This motivates estimating the analytical delta in float32 and adding it to the stock fused read before one receiver cast.

## Is the evidence occurrence identifiable from the question?

A separate decoding probe captures queries before the answer options and keys at the two matched occurrences. Fit seven coefficients on 31 families and evaluate on the 16 monitor families, with all worlds and mirrors. The wrong-question control reassigns queries across width-ranked families within each split and preserves each world's original keys and positions. The metadata head receives position and key/value norm differences. These probes leave the reader output intact.

| Probe | Evidence-occurrence ranking accuracy |
| --- | ---: |
| Raw Flash dot score | 68.8% |
| Metadata and key norms | 70.1% |
| Learned with real question | 68.1% |
| Learned with wrong question | 71.5% |
| Learned with flipped training labels | 43.1% |

The learned real-question score trails metadata by **2.1 points [−19.4, 16.0]** and wrong questions by **3.5 [−20.8, 12.5]**, using paired family intervals. It misses the five-point advancement rule. The wide intervals leave small differences unresolved. The width-ranked query permutation also changes some query lengths and rotary positions. This audit gives no affirmative evidence that the tested contextual score extracts question-specific address information beyond the controls.

## Float32 correction anchored to the stock read

![The two swap implementations give small evidence-specific effects. Coverage varies by layer and head. The real-question probe trails metadata and wrong-question controls.](../demo/wikisql-occurrence.png)

Recompute the two weights in float32 using the original causal route. Apply the derived delta to the stock fused read with one cast to its original dtype. An independent float64 softmax fixture checks both swap formulas, including a protected slot with a missing pair member. The joint permutation applies the proven zero correction and replays the baseline exactly. The separately calculated key and value deltas agree to **0.0013 logits** or better in mean absolute terminal disagreement on the evidence pairs.

| Policy | Absolute movement above background | Change in weakest gold margin | Strict quartets before and after |
| --- | ---: | ---: | ---: |
| Flash | +0.0178 [0.0033, 0.0347] | +0.0111 [−0.0143, 0.0381] | 37/48 → 37/48 |
| Protected | +0.0226 [0.0092, 0.0391] | +0.0094 [−0.0085, 0.0280] | 34/48 → 35/48 |

The effect survives the numerical correction, below the 0.05 threshold in all seeds and both policies. The signed effect remains unresolved. Mean paired irrelevant-edit drift is 0.0445 for Flash and 0.0509 for protected, within the 0.10 limit. The paired intervals use 20,000 family bootstrap draws with three seeds held together. This is one same-token occurrence swap per family on opened WikiSQL. It constrains the tested intervention at this dose and layout.

CPU input audit **55265144**, RTX fused replay **55265555**, RTX decoding probe **55265778**, and RTX float32 correction **55266172** finish under UF DSI. The initial fused submission **55265371** stopped on a missing private-kernel argument before complete monitor records, and its dependent reducer was cancelled. No Bala GPUs were used. [Fused swap aggregates](WIKISQL_OCCURRENCE_FUSED.json) · [Decoding probe](WIKISQL_OCCURRENCE_CONTEXT.json) · [Float32 correction aggregates](WIKISQL_OCCURRENCE_ANCHORED.json)
