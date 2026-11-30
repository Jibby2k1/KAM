# Can a fixed key budget preserve direct evidence access?

Removing the annotated witness from only the dense prompt-query reads suppressed the evidence response in both QASPER and Natural Questions. A reader could exploit this path if it can identify useful old keys from its actual input. Keep the entire input and the protected early-query computation unchanged. After rotary embedding, pack a subset of existing keys and values only for the eight dense prompt queries. All eight queries and their final keys stay contiguous, so the lower-right Flash mask applies as before. [Measured witness access](EVIDENCE_DIRECT_ACCESS.md#matched-edge-removal-results) · [Exact packed causality](ResponseTailWindow.lean)

Reuse the 44 scientific-paper and 56 Natural Questions witness edits for this mechanism screen with all three frozen checkpoints. Keep the first 128 and last 256 positions. Choose the remaining keys from disjoint 256-token blocks of the original sequence, up to **2,048 total**. A question-only BM25 ranking uses document-local IDF and its visible block scores. Compare with a fixed position-only order, an annotated oracle that places witness positions first, the ordinary eight-query dense tail, and the protected reader. Compact readers all retain the same number of keys per prompt. The oracle can use labels. The lexical and position-only readers require only input IDs. Earlier hidden states and token positions stay fixed.

The primary endpoint is the original abstention-token response to removal versus sham. Compare lexical minus position-only response, and lexical minus the ordinary dense tail. Advance to separately frozen native generation only if the lexical gain is at least **0.20 logits** over the position control with a positive lower bound in both corpora, and the paired lower bound versus the ordinary tail is above **−0.20 logits** in both. Also report what fraction of selected sham views include all annotated witness positions, the oracle's headroom, the locked wide score and first-decision prefill latency. Time question extraction, ranking and packing along with synchronized model work. The screen concerns controlled edits and an oracle diagnostic. [Evaluator](../../scripts/eval_kam_lexical_dense_keys.py)

## Fixed-budget results

| Reader | QASPER edit effect | Natural Questions edit effect | Complete witness coverage QASPER / Natural Questions |
| --- | ---: | ---: | ---: |
| Protected | 0.571 | 0.607 | — |
| Ordinary dense tail | 0.802 | 1.060 | 100.00% / 100.00% |
| Position-only 2,048 | 0.633 | 0.736 | 31.82% / 33.93% |
| Lexical 2,048 | 0.856 | 1.193 | 54.55% / 62.50% |
| Oracle 2,048 | 1.151 | 1.375 | 100.00% / 100.00% |

Lexical selection beat the position control by **0.223 logits [−0.246, 0.740]** on QASPER and **0.456 [0.063, 0.865]** on Natural Questions. Against the ordinary tail, the corresponding changes were **+0.054 [−0.302, 0.359]** and **+0.132 [−0.146, 0.416]**. Natural Questions passed both bounds. QASPER missed them, so the shared native advancement gate failed. The oracle retained all annotated witness positions at the same key count and led the lexical readout on both corpora. This leaves a measurable key selection gap on these edits.

Lexical plan creation and forward took p50 **1,118 / 886 ms** on QASPER / Natural Questions, compared with **1,118 / 862 ms** for the ordinary tail. Reducing the key count only in the eight dense prompt rows produced little whole-reader savings. Keep the unmodified dense tail as the serving reference for this comparison. [Paired margins, coverage and prefill](../../results/general_benchmarks_evidence_loss/lexical-dense-keys-summary.json) · [Original HPG receipts](../../results/general_benchmarks_evidence_loss/lexical-dense-keys-outcomes.json.gz) · [Scheduler accounts](../../results/general_benchmarks_evidence_loss/lexical-dense-keys-scheduling.txt)
