# Can a compact reader use the evidence once retrieved?

Use the 116 frozen native MuSiQue development pairs with their original complete and missing 20-passage lists. Compare a four-passage prefix, blind BM25 top four, and an annotated ceiling that preserves every available supporting source and fills unused slots by BM25. Each method keeps the original order of its selected occurrences. The lexical scorer sees the visible question and candidate passages. Its document frequency and length scale come from the disjoint native fitting split. Annotations determine only the ceiling arm and evaluation of retained gold passages. [Native input source](NATIVE_GENERATION_TRANSFER.md)

Keep a 1K token envelope, the original short-answer instruction, matching four-passage budget, the same disjoint filler stream, and 24 greedy output tokens. Compare the matched three fit objectives and both reader policies. Measure first-hop and all-support retention on complete contexts, original missing-support coverage, and exact/F1 answer recovery, rejection and both-version correctness. The protected answer-and-abstention lexical arm passes the native compact retrieval criterion if joint accuracy improves by at least five points over the first-four selection, with lower paired 95% bound above zero and a positive result in at least two seeds. The annotated ceiling and previously frozen full native 8K results are descriptive comparisons. Report CPU selector time and GPU generation batch time, along with output length, separately.

## Frozen CPU retrieval

HPG CPU job 53311689 certified equal four-passage budgets and the original 116 candidate lists for each method. BM25 used document frequency and length estimates from 3,430 disjoint training documents. The selector median was 0.73 ms per candidate list and p95 was 0.96 ms, measured after producing the capped candidate strings.

On complete contexts, first-hop recall rose from 21.55% for the first four to 74.14% for BM25. The paired difference was +52.59 points [41.59, 63.33]. Full support retention moved from 1.72% to 7.76%, a +6.03-point difference [0.00, 12.50]. With missing contexts the selector retained 49.21% of all available supports, versus 25.40% for the first four. The annotated ceiling preserved all physically available supporting sources. [Frozen coverage and input manifest](../../results/general_benchmarks_evidence_loss/compact-retrieve-read-manifest.json) · [Coverage and outcome replay](../../scripts/summarize_kam_compact_retrieve_read.py)

The compact native GPU evaluation was divided by reader policy before any run began, with the protected primary scheduled first. Every original batch, fit and candidate budget is preserved. The paired protected results can be analyzed as a complete panel independently of the Flash condition.

## Matched protected HPG generation

The numbers average three held-out seeds over the same 116 pairs and use the answer-and-abstention checkpoint of each seed.

| Four-passage selector | All-support retention | Intact EM | Intact F1 | Incomplete rejection | Joint exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| First four | 1.72% | 2.59% | 5.10% | 69.83% | 1.44% |
| Blind BM25 | 7.76% | 12.07% | 17.05% | 70.69% | 7.76% |
| Conditioned BM25 | 24.14% | 11.21% | 15.71% | 69.25% | 7.76% |
| Annotated ceiling | 100.00% | 27.30% | 35.47% | 64.08% | 17.53% |

Blind BM25 improved joint accuracy by **6.32 points [2.34, 10.67]** over first-four, with all three seeds positive. It cleared the prespecified +5-point test. The annotated arm improved joint accuracy over first-four by 16.09 points [9.94, 22.94]. Its joint rate was 22.99% at two hops, 12.07% at three hops and 7.78% when the incomplete context retained the terminal passage. The annotation selector supplies a ceiling on evidence availability. It changes selected content in both contexts and can also change answer hints. Answer-only training reached 37.07% intact EM on the annotated inputs with zero joint correctness. The tested reader leaves room for improving evidence use even with full annotated coverage.

The p50 synchronized batch-of-four times were 0.762 s (first-four), 0.766 s (blind BM25), and 0.953 s (annotated). The separate conditioned result used the same model weights and batch shapes. Its additional coverage left joint accuracy unchanged, and it remained well below the annotated arm. [Protected metrics, depth cohorts and timing](../../results/general_benchmarks_evidence_loss/compact-retrieve-read-protected-summary.json) · [27 numeric training and evaluation receipts](../../results/general_benchmarks_evidence_loss/compact-retrieve-read-protected-outcomes.json.gz) · [Conditioned run](CONDITIONED_COMPACT_READING.md#matched-hpg-generation-result)

## Completed Flash comparison

Using the same three balanced checkpoints, Flash intact EM was 5.17% (first-four), 15.52% (blind BM25), and 41.09% (annotated ceiling). Joint exact was 3.74%, 7.18%, and 20.98%. The annotated B4 median was 0.951 s for Flash and 0.953 s for protected. Both policies used the same annotated candidate sources, prompts and 24-token output limit. Generation latency also reflects the output length. [All native compact metrics](../../results/general_benchmarks_evidence_loss/compact-retrieve-read-summary.json) · [45 matched numeric receipts](../../results/general_benchmarks_evidence_loss/compact-retrieve-read-outcomes.json.gz)
