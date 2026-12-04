# Which part of the answer interface changes the decision?

On the same 864 Ohio table views, an empty assistant reply gives 553 strict choices with bare A/B/C and zero unrestricted exact bare letters. Beginning the assistant's reply with **Answer:** gives 864 strict and unrestricted exact choices using space-prefixed letters. Two things change together. The decoder reads from a new final state, and the scorer uses different vocabulary rows. This Ohio-only development diagnostic measures those factors separately. [Original result and exact grade](../stock/RESULT.md)

## Fixed 2 × 2 contrast

Use the already scored second Ohio cohort, its exact source issuance and external score grade, the original 864 views and the same untouched Llama runtime. Reauthenticate the old per-view native worker tape in owner custody. Use the existing two issued prompt shapes and original format positions. Cross these with two disjoint, ordered vocabularies, bare A/B/C IDs 32, 33 and 34 and space-prefixed A/B/C IDs 362, 426 and 356. Each prompt issues exactly one native Flash B1 forward and supplies equal-source score cells in both inventories. Score both observed cells first and require exact agreement with all three archived logits and the unrestricted top token. Use no decimal generation or new source examples.

For a fixed prompt and permitted token inventory \(C\), set \(Z_C=\log\sum_{j\in C}\exp(z_j)\) and \(Z_V=\log\sum_j\exp(z_j)\). For the registered gold label token \(y\in C\), decompose

\[
\log p(y)=\underbrace{Z_C-Z_V}_{\log p(C)}
          +\underbrace{z_y-Z_C}_{\log p(y\,\vert\,C)}.
\]

Compute the two log sums in FP64 from the same native BF16 score words. Preserve exact strict ties, report full-vocabulary option-token conformity and unrestricted exact separately, and use the county-balanced assignment structure. The first term measures mass on the whole inventory. The second measures how well the answer is chosen inside it. At fixed inventory, a prefix effect on the conditional score tests more than moving probability toward option-shaped tokens. At fixed prompt, the inventory comparison measures what changes when the output rows move while the decoder state is held.

Register primary **prefill minus empty, within the space-prefixed inventory** on mean conditional gold log probability and complete strict county success. Report the other matched contrasts and the difference of the within-inventory effects. Give per-view and whole-county paired descriptions, within the four physical position strata. Use 20,000 whole-county draws with a fixed seed 914003. The absolute expected strict scores of the two crossed cells are unmeasured until the study is sealed.

## Readout geometry

For the exact final FP32 lifts \(h_0,h_1\) of the decoder's native last hidden words, compare the two gold-minus-foil margins in each vocabulary inventory. With frozen output matrix row contrast \(w=w_y-w_f\), the ideal real-score change is \(w^\top(h_1-h_0)\). Compute the signed direction cosine \(\langle w,h_1-h_0\rangle/(\|w\|\|h_1-h_0\|)\), the displacement norm, and the difference between ideal and represented BF16 logit change. Also report the corresponding projected margins at each state and whether sign flips separate selected target values from both foils. Keep per-view state, foil identity and score vectors in private custody.

The extended prompt also contains the original final token in its old position before the newly appended assistant words. Compare its final hidden state to the native original endpoint under the same registered full forward. The real causal architecture predicts prefix invariance at shared positions. Exact native equality is a measured numerical control. If shape-dependent BF16 drift appears, quantify it separately and keep those differences out of the vocabulary-row attribution. The two chosen readout positions legitimately differ even when causal-prefix states agree.

This diagnoses the frozen reader's response interface on a repeated development cohort. It keeps the single frozen Texas response format and outcomes outside this study. A residual or value-bank transfer test needs independently registered new data, sites and matched shams.
