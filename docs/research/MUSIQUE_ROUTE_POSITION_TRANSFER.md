# Does shifted route recovery transfer to native MuSiQue?

Varying positions during training recovered bridge coverage on the shifted independent 2Wiki panel while endpoint accuracy declined. Evaluate the same checkpoints on a different corpus at one unseen displacement within the training range and one beyond it. This distinguishes position interpolation from extrapolation. [2Wiki shifted results](DIRECT_ROUTE_POSITION_TRAINING.md#matched-hpg-results)

Select 32 linked and 32 unlinked two-hop questions by stable hash from the frozen native MuSiQue lexical-challenge panel. The six position-diverse fits used only HotpotQA and PG-19. The source questions were previously scored with earlier checkpoint families. Reconstruct the entire native earlier passage and its exact BPE offsets against the archived 8K input. Keep the original prompt at offset zero, then move the passage by 512 or 1,536 tokens as an exact rotation with the existing reference filler. Verify that only the crossed region changes order, the two A/B suffixes stay byte-identical, full token multisets match, and the three bridge-block sets have no overlap. Both shifts were withheld from the HotpotQA fits. [Native lexical and source overlap audit](MUSIQUE_LEXICAL_CHALLENGE.md)

Evaluate the three fixed-position direct route seeds under protected attention. Evaluate the three position-varied direct route and three position-varied endpoint-only seeds with protected and Flash attention. Compute final tile bridge hit rate across the same three layers and matched mirrored endpoint accuracy, by distance and linkage. Preregister recovery at each nonzero displacement as at least 15 points above the corresponding fixed route fit, with a paired family 95% lower bound above zero and positive effects in at least two seeds. Require the lower bound above −5 points against varied endpoint-only for a noninferior answer result. Report all offsets and treat recovery beyond the trained range as the main transfer test.

HPG CPU job 53282732 passed the full passage reconstruction and both token-permutation checks for 64 questions in 54 families. Annotated evidence fell within block indices 1–3 at offset zero, 9–11 at 512 tokens, and 25–27 at 1,536 tokens. [Frozen input and source fingerprint](../../results/general_benchmarks_evidence_loss/mu-route-transfer-manifest.json)

## Matched HPG results

| Bridge displacement | Protected hits, fixed → varied route fit | Paired hit change, points [95% interval] | Protected accuracy, varied endpoint → varied route fit | Paired accuracy change, points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| 0 tokens | 99.74% → 77.04% | −22.70 [−23.90, −21.61] | 53.65% → 47.40% | −6.25 [−14.21, +2.61] |
| 512 tokens | 24.62% → 67.99% | +43.36 [+40.29, +46.35] | 52.60% → 48.44% | −4.17 [−12.31, +4.69] |
| 1,536 tokens | 3.72% → 63.04% | +59.32 [+57.93, +60.70] | 55.21% → 43.23% | −11.98 [−19.75, −3.45] |

Both shifted conditions passed the hit recovery criterion across all three seeds. Both failed endpoint accuracy noninferiority. At 1,536 tokens, beyond the largest 896-token training shift, the three layers hit 20.66%, 82.38% and 86.07%. Flash inference on the same varied-position weights also lost accuracy at that offset, 55.21% → 43.75% (−11.46 points [−18.41, −4.37]). This extends the separation between routing and endpoint scores to another corpus and a displacement beyond training. Jobs 53267210, 53278526, 53281110, 53281705, 53281729, 53282204, 53283436, 53283454 and 53283820 completed the nine checkpoint evaluations. [Full scores by offset and linkage](../../results/general_benchmarks_evidence_loss/mu-route-transfer-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/mu-route-transfer-outcomes.json.gz)
