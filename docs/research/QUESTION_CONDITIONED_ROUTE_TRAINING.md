# Can direct question supervision teach the route to select relevant evidence?

Position-varied training learned to distinguish a real bridge from background. When both passages were real bridges, independently switching the question produced no clear route preference. Fit a new auxiliary control in which there are two genuine bridges and the question is the only cue that identifies the required one. [Question and terminal cue factorial](ROUTE_QUERY_SPECIFICITY.md#matched-hpg-results)

Reconstruct the 128 frozen HotpotQA training questions and exact annotated bridge token spans. Pair questions by linked status and use two different bridge passages with disjoint document keys and neither bridge anchor in the other question or visible evidence and options. Use all 128 questions in 64 pairs. Reuse only HotpotQA training filler, with both bridge anchors excluded. Assign two fixed older sites per pair. Audit equal token counts, identical tokens outside swapped regions and exact block targets. Put the question after both bridges and before the final query tile. That tile can see both bridge bodies and the full question. Omit terminal candidates entirely from this auxiliary prompt.

Start the same three original adapter seeds from the same initial checkpoint. Keep the ordinary position-diverse HotpotQA endpoint tasks, 0.25 endpoint coefficient, frozen Flash KL teacher, PG-19 batches and optimizer schedule identical across arms. At each step, process the same additional question-only input in both arms. On layers 8, 16 and 24, compare the log mean of the exponentiated block scores within the relevant and alternative bridge groups. The mean normalizes the group size. Fit that two-way loss at weight 0.1 or run the same computation at weight zero. Both arms see the same 128 schedule and use the same input token budget. Require both three-step pilots.

Use 32 genuine-bridge native MuSiQue pairs for the primary 8K mechanism test, frozen before fitting. These used a different publisher corpus and excluded the original HotpotQA training items. In each of two slot orientations, vary the question while holding the whole earlier prefix fixed. The primary metric is the matched supervision effect on within-site retrieval, averaging over both sites, heads and layers. Require at least +10 points, a paired family 95% lower bound above zero and a positive estimate in all three seeds. The panel previously motivated the hypothesis. Its new rendering tests transfer across fitting corpora and context lengths.

Also test mirrored endpoint accuracy on the intact 128-question native MuSiQue challenge at 4K and 8K and the 256-question HotpotQA holdout at 8K. Compare the same weights under Flash and protected inference, with PG-19 perplexity from the same 23 books. For the 8K protected claim require both endpoint lower bounds above −5 points and perplexity within 1% of control. Report any accuracy penalty even if the route-effect gate passes.

HPG CPU job 53290983 verified the input contract and froze all 64 HotpotQA training pairs and 32 native MuSiQue pairs. The native panel uses 16 linked and 16 unlinked pairs. [Training certificate](../../results/general_benchmarks_evidence_loss/question-route-train-manifest.json) · [Held-out certificate](../../results/general_benchmarks_evidence_loss/question-route-native-manifest.json)

## Matched HPG results

All six matched fits and evaluations completed. On 32 native MuSiQue pairs, the 8K route preference for the question's bridge over the other genuine bridge changed from **+0.04 to +0.22 points**, a matched gain of **+0.17 [−0.03, +0.43]**. The three seed effects were −0.06, +0.50 and +0.07 points. The linked and unlinked estimates were +0.32 and +0.03 points. Layers 8, 16 and 24 contributed −0.14, +0.24 and +0.42 points. The route criterion missed its +10-point threshold and its lower-bound and seed checks.

| Native panel and reader | Endpoint only | Endpoint and question route | Paired difference, percentage points |
| --- | ---: | ---: | ---: |
| Native MuSiQue, 4K protected | 63.28% | 65.36% | +2.08 [−2.30, +6.43] |
| Native MuSiQue, 4K Flash | 70.31% | 72.40% | +2.08 [−1.98, +6.19] |
| Native MuSiQue, 8K protected | 52.34% | 50.00% | −2.34 [−6.89, +2.27] |
| Native MuSiQue, 8K Flash | 56.51% | 53.65% | −2.86 [−7.52, +1.64] |
| Fresh HotpotQA, 8K protected | 65.89% | 67.58% | +1.69 [−1.43, +4.82] |
| Fresh HotpotQA, 8K Flash | 72.01% | 71.22% | −0.78 [−3.65, +2.08] |

Protected PG-19 at 8K was 11.9143 → 11.9318 (+0.15%). The protected HotpotQA lower bound passed −5 points, and the protected MuSiQue lower bound missed it. The joint claim therefore failed both route transfer and quality preservation.

Compare the exact discrete selections with the differentiable gold-versus-rival contrast and the cutoff against all eligible blocks. Inspect fit inputs separately from held-out items and match positions before attributing the effect to cross-corpus transfer. The independent 2Wiki fixture was frozen before these scores. [Independent confirmation](QUESTION_ROUTE_2WIKI_CONFIRMATION.md)

[Summary by linkage, layer and seed](../../results/general_benchmarks_evidence_loss/question-route-summary.json) · [Fit, pilot, and evaluation receipts](../../results/general_benchmarks_evidence_loss/question-route-outcomes.json.gz) · [Training and evaluator](../../scripts/train_kam_question_route.py) · [Paired summarizer](../../scripts/summarize_kam_question_route.py)
