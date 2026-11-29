# Can direct answer and abstention training improve grounded generation?

The endpoint loss increased free-form answer recovery on intact 8K passages but reduced correct rejection when a known support was removed. Keep the exact same held-out texts and scoring. Continue the same three protected evidence checkpoints with no auxiliary gradient, affirmative answer supervision alone, or a balanced loss on the intact and removed-support versions. These arms test whether a model can learn when to answer as well as what to answer. [Frozen generation transfer](CANDIDATE_FREE_DELETION.md)

The 54 disjoint MuSiQue training pairs come from the exact-deletion training pool, equally split at two and three hops. Preserve the matched evidence edit and the existing generation instructions, with no answer options. Train over 128 steps balanced across early and late support placements at 4K and 8K and across both depths. The intact target is the publisher's short answer and EOS. The edited target is exactly `INSUFFICIENT` and EOS. Every arm executes both forwards and backwards at the same widths with the same inputs, labels, parameter count, warm weights, optimizer schedule, PG-19 loss and frozen Flash KL teacher. The auxiliary losses are zero, the intact per-token CE, or the mean of the two per-token CEs, each with the fixed multiplier 0.25. The second arm controls for transfer to the response format itself. Check source provenance, matched widths and exact token-content differences before any GPU training, then require the three matched pilots to pass both widths.

For the frozen 60-pair holdout, report 4K and 8K results for both Flash and protected inference. Keep the paired support change, 24-token greedy budget and exact future-token invariance gate. Evaluate answer EM and word F1, exact and relaxed abstention, false rejection, correct answer with missing evidence, and pair correctness. The primary result is protected pair correctness in the clean 36 at 8K. Require at least +5 points over each comparator, lower paired 95% bounds above zero, and improvement in at least two of three seeds for each. Require the lower bound for intact EM versus answer-only to exceed −5 points. Report all 60, the duplicate-witness subset and the already fixed 4K holdout alongside the primary result. Report PG-19 perplexity and measured fit time. MuSiQue transfer outside these exact scripted edits remains a separate question.

HPG CPU job 53308857 certified all 54 train-only publisher targets and both exact context layouts. The public manifest contains source hashes, target-length counts and case metadata. [Matched input certificate](../../results/general_benchmarks_evidence_loss/answer-abstention-fit-manifest.json)

## Matched training and throughput

All three GPU pilots and all nine full fits passed source, seed, exposure, checkpoint and teacher checks. The fit trains both auxiliary views in each arm and holds its compute schedule and 2.10 million input tokens constant. The measured fit loops took 289.21 to 293.95 seconds on RTX PRO 6000. Peak allocated memory was 53.40 GiB in every arm. Effective input throughput was 7,134 to 7,251 tokens per second. Timing excludes model setup and evaluation.

| Auxiliary objective | Training answer CE | Training abstention CE |
| --- | ---: | ---: |
| No auxiliary gradient | 2.1791 | 0.8662 |
| Answer only | 0.7914 | 3.3504 |
| Answer and abstention | 1.0921 | 0.1332 |

The table averages the matched sampled fit examples at steps 32, 64, 96 and 128 across three seeds. The answer-only objective learned its positive target while the incomplete-context target's CE increased. The balanced objective reduced both target losses versus the no-auxiliary control. Held-out generation remains a separate evaluation. [Training system and objective audit](../../results/general_benchmarks_evidence_loss/answer-abstention-fit-audit-summary.json) · [Twelve numeric fit and pilot receipts](../../results/general_benchmarks_evidence_loss/answer-abstention-fit-audit-outcomes.json.gz)

## Held-out matched HPG results

The balanced objective cleared both prespecified joint-gain comparisons on the 36 clean 8K pairs with protected inference. Joint correctness improved by **5.56 points [0.98, 10.78]** over the no-auxiliary continuation and **7.41 points [1.96, 13.89]** over the answer-only fit. All three seeds improved against both. It missed the intact-answer noninferiority guardrail. Intact exact match fell by **13.89 points [−25.44, −4.17]** against answer-only training. The full primary decision was therefore negative.

The table averages all three seeds on the 36 clean pairs. Triples are no auxiliary gradient, answer-only, and answer-and-abstention.

| Reader | Width | Intact EM | Intact word F1 | Edited rejection | Both versions correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 4K | 26.85 / 44.44 / 27.78% | 29.08 / 50.73 / 30.58% | 53.70 / 0.00 / 74.07% | 6.48 / 0.00 / 12.04% |
| Protected | 8K | 16.67 / 39.81 / 25.93% | 23.14 / 49.31 / 30.24% | 44.44 / 0.00 / 67.59% | 1.85 / 0.00 / 7.41% |
| Flash | 4K | 29.63 / 52.78 / 35.19% | 37.26 / 60.18 / 43.38% | 47.22 / 0.00 / 38.89% | 8.33 / 0.00 / 5.56% |
| Flash | 8K | 17.59 / 49.07 / 37.96% | 26.08 / 59.05 / 46.33% | 62.96 / 0.00 / 42.59% | 4.63 / 0.00 / 7.41% |

On all 60 pairs, protected joint correctness was 6.67 / 0.00 / 13.89% at 4K and 2.78 / 0.00 / 10.00% at 8K. The balanced 8K protected arm abstained on 51.85% of intact clean cases, versus 39.81% for the no-auxiliary continuation. The answer-only arm produced no exact rejection on any clean or full 4K/8K cell. At 8K the corresponding PG-19 perplexities were 11.8713 / 11.9470 / 11.9236 for protected and 10.4747 / 10.5454 / 10.5261 for Flash. Every generation shard preserved the exact 513,024-logit future-token mutation check.

![Exact match, rejection, and both-version correctness at 4K and 8K](../../results/general_benchmarks_evidence_loss/answer-abstention.png)

[Complete metrics by width and reader](../../results/general_benchmarks_evidence_loss/answer-abstention-summary.json) · [54 original numeric receipts](../../results/general_benchmarks_evidence_loss/answer-abstention-outcomes.json.gz) · [Reproducible figure](../../scripts/plot_kam_answer_abstention.py)
