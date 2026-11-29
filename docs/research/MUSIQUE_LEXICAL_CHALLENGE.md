# Native MuSiQue with lexically similar endpoints

After the HotpotQA shortcut audit, build a fresh MuSiQue comparison with native two- and four-hop questions. Use the exact MuSiQue-Ans development member used in the earlier project. Exclude earlier evaluation IDs and normalized question wordings from the recorded native, endpoint, and long-context panels. Exclude shared source-document IDs, normalized titles and body fingerprints with endpoint-supervision training and the prior MuSiQue long-context pools.

For each question, keep the gold terminal passage and the earlier annotated chain. Search the question's native non-supporting paragraphs for candidates containing no gold answer alias. In each linked/unlinked stratum, rank the foils by proximity to the gold in the already frozen question/endpoint and earlier-aware lexical scores. Use the sum of their absolute score differences. This selects no model checkpoint or neural outcome. For the four-hop examples, allocate an equal per-passage token budget to the earlier chain and require the literal bridge span to remain outside the forced first block. Verify the visible question, earlier passage and endpoints match across widths.

First measure eligibility and the realized depth/link counts on CPUs. Freeze up to 64 questions per cell, equally many across all four cells, if at least 16 are eligible per cell. Report the lexical controls by depth and link status. Use the frozen model endpoints and the token-matched earlier/background intervention on the final panel. Preserve this as a challenge panel with its own scorecard row.

## Development-member feasibility and adaptation

The original development-only feasibility pass found 20 eligible unlinked two-hop questions, one linked two-hop question and zero four-hop questions after the disjointness and edit checks. No model comparison was scored on that panel. Increase the source supply using the publisher's train member as evaluation-only material for these HotpotQA-supervised adapters. Verify the original archive against the earlier MuSiQue fixture, match its development member byte for byte and keep the same document, wording and question exclusions. The public source split is recorded separately from its use as a held-out adapter evaluation. Use the same depth/link quotas and lexical foil rule. [MuSiQue publisher download instructions](https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh)

The first training-member scan supplied 64 per link group at two hops, and just seven linked and eight unlinked cases at four hops. Before scoring checkpoints, revise the eligibility procedure to select the rarer four-hop questions first and test up to three successively close native foils within each stratum. Distinct support paragraphs may share a Wikipedia article within one question. The same article and answer-bearing documents still cannot recur across selected questions, and the foil comes from a different article. Freeze up to 64 per link stratum within each depth with 16 as the minimum. If a depth stays below the minimum, leave it out of the GPU panel and publish the eligibility count.

## HPG results on 128 frozen two-hop questions

The final panel has 64 linked and 64 unlinked examples in 104 question families. The first three shape and lexical controls gave 44.53% for structural features, 47.66% for question and endpoint words, and 59.38% when earlier words enter the lexical score. These are deterministic accuracies on the same frozen candidates. The revised freeze still supplied only seven linked and eight unlinked four-hop examples, below the 16-per-cell threshold. The GPU comparison covers two-hop MuSiQue.

The three paired evidence-loss and control checkpoints were trained under protected attention. Each was evaluated with either reader. The table reports mirrored endpoint accuracy on intact inputs and the paired 95% question-family interval, conditional on the three fitted seeds.

| Width and inference | Control | Endpoint loss | Paired difference, percentage points | Linked / unlinked differences |
| --- | ---: | ---: | ---: | ---: |
| 4K protected | 60.68% | 77.60% | +16.93 [9.31, 24.44] | +20.31 / +13.54 |
| 4K Flash | 77.60% | 86.46% | +8.85 [2.51, 15.60] | +18.23 / −0.52 |
| 8K protected | 53.91% | 54.95% | +1.04 [−7.47, 9.55] | +4.69 / −2.60 |
| 8K Flash | 50.78% | 66.67% | +15.89 [7.34, 24.72] | +24.48 / +7.29 |

The exploratory paired width contrast found a 15.89-point reduction in the protected gain from 4K to 8K [−26.26, −5.64], with a reduction in every seed. At 8K the paired supervision gain was 14.84 points greater under Flash than protected [3.76, 26.26], using the same six checkpoints. This comparison changes the inference policy on fixed weights.

Earlier-passage removal at the same token count left a 19.01-point protected benefit at 4K. At 8K, the protected accuracy sensitivity interaction was +2.34 points [−3.83, 8.27]. The matched background-versus-earlier edit increased the protected signed margin interaction by 0.100 logits [0.007, 0.194]. Under Flash the 8K accuracy interaction was +4.69 points [0.73, 8.94] and the margin interaction was +0.136 logits [0.081, 0.194]. The paired results support a limited margin-level effect for the 8K protected reader, with uncertain decision-level gains.

The CPU feasibility jobs were 53258659, 53260012 and 53260511. The six GPU comparisons completed on RTX PRO 6000 via HPG jobs 53263260, 53263624, 53263625 and 53263626. All six are replayed against their original core checkpoint receipts. [Source fingerprints](../../results/general_benchmarks_evidence_loss/mu-lexical-source.json) · [Frozen manifest](../../results/general_benchmarks_evidence_loss/mu-lexical-manifest.json) · [Development eligibility](../../results/general_benchmarks_evidence_loss/mu-lexical-dev-eligibility.json) · [First train-member eligibility](../../results/general_benchmarks_evidence_loss/mu-lexical-train-eligibility.json) · [Paired summary](../../results/general_benchmarks_evidence_loss/mu-lexical-summary.json) · [Original logits](../../results/general_benchmarks_evidence_loss/mu-lexical-outcomes.json.gz)
