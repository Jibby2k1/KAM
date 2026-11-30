# Can a contextual reader resolve the evidence binding?

Reuse the independent 256 HotpotQA and 256 2Wiki article pairs from the language-shift experiment. Each pair has a two-by-two design crossing the requested role and a swap of role assignments, repeated in four grammar and vocabulary conditions. These are controlled adaptations of natural articles. Each assignment is explicit in the authored note. Article pairs were held out from the earlier readout fits. The experiment is a mechanism follow-up on that panel.

Evaluate pinned untouched Llama 3 8B Instruct and the same pinned frozen E5 encoder. Follow the parent manifest exactly. Run on RTX PRO 6000 with fixed decoding and no fitting, prompts selected before results. Test both candidate orders for every view. Score an exact tie as a miss. A complete quartet requires all four labels in both orders.

- **Full Llama.** Present the request and assignment note in their stored order and give both full candidate passages. Read the next-token A/B logit margin.
- **No note.** Keep the request and passages, dropping the assignment. Check collisions with identical inputs and opposite labels across both assignments. This control must solve zero complete quartets and cannot exceed 50% strict view accuracy.
- **Names only.** Replace the full candidate passages with their titles. This conditions on the same note and measures whether the model can resolve the role using the visible names alone.
- **Names then E5.** Use the winning title from names only to encode a new query that specifies that exact title. Select the closer cached passage with frozen E5. Retain ties as failures in either stage.
- **Oracle name then E5.** Give the same second stage the gold resolved title for a ceiling on this two-candidate read. This uses an annotation. The live two-stage control only uses Llama's predicted title.

Report every grammar and vocabulary condition, strict mirrored view accuracy, complete quartets, the full-versus-no-note and names-versus-full paired effects, and signed-margin diagnostics. Resample article pairs within corpus for intervals. An accessible contextual signal requires at least 50% complete quartets in each corpus for full Llama and a paired lower bound above 25 points over no note. If the named oracle solves at least 95% of complete quartets on both panels, compare live names+E5 with full Llama. A loss of at most 2 points with a paired lower bound above −5 points and shorter paired batch latency justifies a fresh panel. Report wall time including prompt tokenization and E5 query encoding on the live path, with cached article keys and warm model weights on both paths. Cached E5 keys use both visible documents. These small pools and explicit role mappings do not measure corpus search. [Frozen input verification](EVIDENCE_BINDING_LANGUAGE_SHIFT.md) · [Comparison source](../../scripts/eval_kam_binding_contextual_control.py)

## HiPerGator results

Each cell is the percentage of complete quartets, requiring correctness in both candidate orders for all four views. Both corpora contribute 256 distinct article pairs. The same pair contributes to every language condition.

| Corpus, reader | Familiar | New roles | New grammar | Both unfamiliar |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA, full Llama | 0.78% | 0.39% | 0.00% | 0.00% |
| HotpotQA, names only and names then E5 | 39.45% | 33.59% | 9.38% | 8.59% |
| 2Wiki, full Llama | 0.39% | 0.00% | 0.00% | 0.00% |
| 2Wiki, names only and names then E5 | 27.34% | 25.00% | 10.16% | 9.38% |
| Both sources, no note | 0.00% | 0.00% | 0.00% | 0.00% |
| Both sources, E5 with oracle resolved title | 100.00% | 100.00% | 100.00% | 100.00% |

Full Llama missed the accessibility gate. The names-only contrast gained **22.46 points [19.34, 25.68]** in HotpotQA and **17.87 [14.94, 20.90]** in 2Wiki, averaged over surfaces. Unseen grammar caused a much larger drop than unseen role terms in the compact prompt. The E5 second stage preserved every live names-only classification and tie. It recovered every oracle selection when given the resolved name printed in the passage. This is a diagnostic of two-way name-to-passage matching and explicitly authored assignments.

With warm checkpoints and resident E5 passage keys, the two-stage path had p50 **85.6 ms** versus **196.4 ms** on HotpotQA and **85.4** versus **187.8 ms** on 2Wiki for 16 presentations. The paired median savings were **57.28%** and **56.09%**. These timings include the Llama tokenizer and live E5 query encoding. The full-passage score floor limits the interpretation of that speed comparison. Tokenization failed before scoring in the first two shards. The registered chat tokenizer repaired both without changing prompts, data, or gates. [Frozen scores and paired timings](../../results/nonlinear_qk_evidence_binding/contextual-summary.json) · [Original receipts](../../results/nonlinear_qk_evidence_binding/contextual-outcomes.json.gz) · [Scheduler record](../../results/nonlinear_qk_evidence_binding/contextual-scheduling.txt)

## What changes when the margins are combined first?

The primary result required two correct decisions. As a separate exploratory replay, change the order of operations. Give the two observed A/B scores their candidate-relative signs and average before taking the winner. This cancels a common additive slot offset. The score remains sensitive to changes in content interpretation across the two presentations.

| Construction | HotpotQA familiar / both unfamiliar | 2Wiki familiar / both unfamiliar |
| --- | ---: | ---: |
| Full Llama, pool continuous scores | 70.31% / 46.88% | 83.20% / 51.56% |
| Llama titles only, pool continuous scores | 95.31% / 75.00% | 97.27% / 76.17% |
| Route per order to E5 before pooling | 67.58% / 47.66% | 58.98% / 49.61% |
| Full Llama, cross-corpus constant correction | 3.91% / 0.00% | 2.34% / 0.00% |

On the four surfaces jointly, pooled full-context scores beat the strict comparison by **58.20 points [54.00, 62.30]** on HotpotQA and **68.55 [64.84, 72.27]** on 2Wiki. On familiar wording, even a separate optimal constant per article pair could restore all four choices in only **11.72%** and **10.55%** of full-passage quartets. The intersection of the four acceptable offsets often vanishes. Removing the note left zero complete quartets even when pooling. Early hard routing to E5 erased part of the continuous evidence. A two-stage implementation can pool the Llama scores first and select a title once. Replay of the oracle lookup and strict decisions establishes the possible quality of that order of operations. That implementation has not been timed here. [Exploratory replay and intervals](../../results/nonlinear_qk_evidence_binding/contextual-mirror-audit.json) · [Answer-order proofs](AnswerOrder.lean) · [Fresh layout comparison](EVIDENCE_BINDING_PROMPT_LAYOUT.md)
