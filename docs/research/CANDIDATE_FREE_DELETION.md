# Does the adapter’s evidence use transfer from classification to generated answers?

Reuse the 60 frozen one-support replacements. This reuses a diagnostic question set and changes the output task. Preserve the original positive and negative candidate token sections byte for byte. Add identical reference filler to a common width within each pair and place the same question immediately before generation. Request a short answer, or the word `INSUFFICIENT` when a required link is missing. There are no answer options. The original annotation gives the removed link and 36 pairs have no duplicate literal witness in the remaining supports. [Original exact edit](MUSIQUE_SUPPORT_DELETION.md)

Start from the three paired endpoint control and endpoint-loss seeds. Freeze both the weights and the Flash and protected inference policies. Run 4K and 8K at matched input widths, greedy decoding and a 24-token cap. Use a fixed causal token envelope and gather the hidden state at the last known position at each step. Stop each sequence at a model EOS token. Audit exact vocabulary logits under a mutation of all future filler tokens before scoring. The production latency comparison is separate from this cache-free fidelity test.

On intact contexts report normalized exact match and word F1 against the publisher answer and aliases. On edited contexts report rejection, matched gold-answer emission, and whether both versions were handled correctly. The primary endpoint is 8K protected pair correctness on the 36 clean pairs. Report all 60 and the duplicate-witness subset separately. The endpoints use three seed-specific estimates and paired family intervals. Predefine a worthwhile positive effect as at least five points with a positive paired lower 95% bound, and at least two positive seeds. Additionally report cap stops, budget and elapsed GPU time. An extra descriptive score on incomplete contexts uses the fixed abstention strings `insufficient`, `insufficient evidence`, `insufficient information`, `not enough evidence` and `not enough information`. Preserve labels as evidence-removal outcomes, since missing publisher supports do not exclude memorized or alternate reasoning.

HPG CPU job 53297555 copied the exact 60 positive and negative candidate sections into both widths. It joined the publisher answers and aliases from the pinned MuSiQue-Full train member, which was held out from the original HotpotQA-supervised adapters. All 60 normalized wordings matched the publisher and were identical across the fit arms.

[Manifest and source fingerprints](../../results/general_benchmarks_evidence_loss/candidate-free-deletion-manifest.json) · [Fixture builder](../../scripts/prepare_kam_candidate_free_deletion.py) · [GPU evaluator](../../scripts/eval_kam_candidate_free_deletion.py) · [Paired summarizer](../../scripts/summarize_kam_candidate_free_deletion.py)

The GPU pilot produced exact agreement across 513,024 vocabulary logits per width and reader after future-filler mutation. Each unclaimed 8K evaluation then used three fixed contiguous chunks of 20 pairs. Chunk boundaries preserve every four-input batch, prompt, seed and policy. This lets shorter HPG allocations complete the same frozen evaluation. The summarizer verifies the original fixture hash and rejoins the 60 pairs in their registered order.

## Matched HPG results

These percentages average the same three seeds. Pair correctness requires both exact answer on the intact context and exact abstention on its edited counterpart. The 8K protected primary result failed the recorded threshold. On the 36 clean pairs, the endpoint loss increased pair correctness from 0.93% to 2.78%, a change of +1.85 points [−1.85, +5.56]. It increased intact EM by 11.11 points [4.63, 18.64] and lowered exact rejection by 34.26 points [−45.37, −23.53].

| Reader | Context | Intact EM | Intact word F1 | Edited exact rejection | Both versions correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 4K | 6.48 → 24.07% | 8.74 → 28.23% | 90.74 → 55.56% | 1.85 → 7.41% |
| Protected | 8K | 4.63 → 15.74% | 7.49 → 23.18% | 82.41 → 48.15% | 0.93 → 2.78% |
| Flash | 4K | 12.96 → 25.93% | 17.28 → 35.54% | 78.70 → 44.44% | 6.48 → 6.48% |
| Flash | 8K | 2.78 → 15.74% | 4.01 → 21.47% | 91.67 → 69.44% | 0.00 → 5.56% |

On all 60 pairs at 8K, protected pair correctness moved from 3.89% to 2.22%. The adapted protected reader produced the publisher's exact answer on 17.78% of edited trials versus 5.56% in the base continuation. In the clean group the same measure moved from 4.63% to 12.04%. The relaxed strings gave the same rejection counts. The protected 8K arm exhausted the 24-token cap on 7.22% of intact and 4.44% of edited trial presentations across all 60. The compact control and the current result motivate matched direct answer and rejection training. [Full statistics](../../results/general_benchmarks_evidence_loss/candidate-free-summary.json) · [24 signed numeric receipts](../../results/general_benchmarks_evidence_loss/candidate-free-outcomes.json.gz) · [Compact comparison](CANDIDATE_FREE_COMPACT.md#hpg-readout) · [Direct training protocol](ANSWER_ABSTENTION_FIT.md)
