# Confirm question-conditioned routing on a third 2Wiki partition

Reserve the two prior 2Wiki panels, all original training document and title hashes, and older archived questions before selecting candidate bridges. Keep the same logical task as the MuSiQue question-only panel. Place two real bridges for separate questions at matched sites, remove terminal candidate cues, and switch the question while keeping the full earlier prefix fixed.

The first candidate audit returned 29 linked cases and missed the initial target of 32 questions per linkage condition. The subsequent visible-passage audit found 42 unlinked and 21 linked cases in the 24-target supply. Before any scoring, freeze the largest even matched size up to 24 per condition. HPG CPU job 53294397 certified 20 questions in each condition and 20 pairs overall. The matched links and unrelated question families are fixed across all six checkpoints.

Use the same protected read and measure the bridge selection contrast conditional on its site, averaging both orientations, query heads and layers 8, 16 and 24. Compare all three fitted seeds against the same endpoint-only control. Apply the same confirmation gate as for native MuSiQue. Require at least a 10-point supervision effect, a positive family-paired lower 95% bound and three positive seed estimates. Use the paired interval to reflect the smaller holdout. [Training protocol and primary panel](QUESTION_CONDITIONED_ROUTE_TRAINING.md)

[Pre-fit manifest](../../results/general_benchmarks_evidence_loss/question-route-2wiki-manifest.json) · [Eligibility audit](../../results/general_benchmarks_evidence_loss/question-route-2wiki-eligibility.json) · [Fixture builder](../../scripts/prepare_kam_question_route_2wiki.py) · [Evaluator](../../scripts/eval_kam_question_route_2wiki.py) · [Summarizer](../../scripts/summarize_kam_question_route_2wiki.py)

## Matched HPG confirmation

Average route preference changed from **−0.08 to +0.15 points** on the 20 independent pairs. The matched effect was **+0.23 [0.03, 0.42]** points, with seed differences +0.01, +0.70 and −0.03. Linked and unlinked point estimates were +0.26 and +0.20 points. The estimated increase is small relative to the locked +10-point criterion, and the all-positive seed criterion also failed. Six evaluations completed on HPG job 53295309. [Paired estimates](../../results/general_benchmarks_evidence_loss/question-route-2wiki-summary.json) · [Exact output receipts](../../results/general_benchmarks_evidence_loss/question-route-2wiki-outcomes.json.gz)
