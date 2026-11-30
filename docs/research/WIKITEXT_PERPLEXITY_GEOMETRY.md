# Does the WikiText perplexity ranking depend on evaluation windows?

The same fixed KAM and dot checkpoints give opposite 8K perplexity rankings on WikiText and GovReport. In the native evaluations, WikiText allows context across article boundaries and uses a stride of 1,024. GovReport resets at each report and uses a stride of 2,048. Cross both window choices on WikiText with the same base model and six fitted checkpoints before interpreting the gap by genre. Use the original tokenized publisher test section and its 62 archive article boundaries. Score the same noninitial targets in each article for all four conditions. Record the original whole-stream control's all-token result as a replay check. [Original WikiText result](WIKITEXT_FULL_PERPLEXITY.md#full-publisher-test-results) · [Complete GovReport result](GOVREPORT_PERPLEXITY.md#complete-200-report-results)

| Context boundary | Target stride |
|---|---|
| Whole stream | 1,024 |
| Whole stream | 2,048 |
| Reset at every article | 1,024 |
| Reset at every article | 2,048 |

Use 8,192 tokens of maximum causal input and the same matched RTX software stack, checkpoint pins, chunked vocabulary projection, and once-per-target accounting. Require the original stream-with-1,024 replay to match published all-target NLL to within **0.00001 nats/token** for each checkpoint before interpreting the new cells. The separate replay check scores the 61 omitted starts that had a predecessor in the continuous stream. The key comparison is paired KAM minus dot under article resets and stride 2,048. Compare it with absolute and relative effects under each geometry, using article-bootstrap intervals. Report whether the sign persists and whether the geometry-by-adapter interaction can explain the original cross-corpus difference. The GovReport comparison still differs in source length and genre.
