# Does training contextual addressing improve ordinary language modeling?

Frozen geometry can help identify the correct continuation among lexically tied candidates. This experiment continues training the decoder itself and gives its address states a direct loss on that choice. Supervised dot and SiLU scores both improve conditional selection relative to matched controls. Both end with slightly worse ordinary language-model likelihood than native-only training.

![Native likelihood curves remain close, and neither contextual auxiliary arm meets the all-byte advancement threshold after 256 matched updates.](../demo/native-address-continuation.png)

## Matched continued pretraining

The four arms start from the same existing recent-window checkpoint and optimizer state for each of three seeds. Each sees the same training order, tokenizer, 256 updates, and 524,288 scored target bytes. There are no extra model parameters. All four compute the same conditional objectives. The native-only model gives those objectives zero training weight. Dot and SiLU arms add a conditional loss on candidates tied in exact positive suffix depth, cumulative count, and within-depth multiplicity. The sham supplies the same classes and amount of extra computation while rotating the target token within each class.

The conditional objective uses all eligible older positions and averages their scores per candidate token. The actual language model retains its recent-window attention. This tests whether shaping final-layer query/key states can improve the ordinary language-model objective and whether a subsequent count-preserving older-history read uses the learned distinction. Target identity is used by the auxiliary loss, with no inference role. [Lean checks for matched target counts and marginalization](MatchedSham.lean)

## Conditional improvement and ordinary language-model quality

The final evaluation covers 128 previously opened development hosts, 32,768 target bytes, and 1,794 target-present tie classes. Intervals resample paired hosts and average the three paired seeds.

| Training arm | Ordinary local token perplexity | Native gain vs. native-only (millibits/byte) | Native gain vs. sham (millibits/byte) |
| --- | ---: | ---: | ---: |
| Native only | 28.3150 | Reference | — |
| Dot auxiliary | 28.3317 | −0.40 [−0.69, −0.11] | +0.08 [−0.31, 0.46] |
| SiLU auxiliary | 28.3424 | −0.66 [−0.97, −0.34] | −0.18 [−0.48, 0.14] |
| Rotated-label sham | 28.3350 | −0.48 [−0.75, −0.20] | Reference |

At the conditional endpoint, dot supervision improves its matching dot read by **1.43 [1.12, 1.75] millinats per class** relative to sham. SiLU supervision improves its matching SiLU read by **0.99 [0.79, 1.19]**. These matched-control effects demonstrate that the representation responds to correct auxiliary targets. Applying the learned geometry through the bounded, count-preserving read gives no clear held advantage over each model's own count mixture. The additional supervision thus improves the explicitly trained choice without delivering a gain in ordinary prediction under this architecture and training budget.

Neither arm passes the 2 millibit/byte native criterion against both controls. No new model scores from the December 10 federal tape were opened.

## Coverage and scope

A model-blind census found 415 cross-host conflicting signatures across 4,096 archived fit hosts. The 128 archived development hosts supplied only five, below the declared 30-signature qualification for a natural conflict-specific benchmark. The general all-byte and conditional evaluations use their stated denominators. They cannot establish that the architecture generalizes to a population of independently matched natural conflicts.

All twelve HPG training tasks completed on RTX 6000 GPUs in array 55217150 and used no Bala reservation. The warm-start smoke job 55217148 and archived CPU census 55216916 also completed. [Matched checkpoint data](NATIVE_ADDRESS_CONTINUATION_RESULTS.json) · [Exact lexical conflict census](NATIVE_ADDRESS_CONFLICT_CENSUS.json)

## An independent conflict panel is now available

A separate source-only audit pinned Wikimedia's English Wikipedia snapshot (2023-11-01) at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. It selected articles by a fixed index-hash schedule and retained 881 independent article windows, totaling 225,536 target bytes, after 64-byte overlap checks against registered fitting, development, archived held, and December tapes. The final model-blind census finds **101 cross-article conflicting signatures**, exceeding the preset 30-signature qualification. Ninety have a one-token suffix, five have two, and six have three. The original archive remains the evaluation source for this training report. The encyclopedia model outcomes are unopened. [Wikimedia dataset and license](https://huggingface.co/datasets/wikimedia/wikipedia) · [Source-only coverage receipt](NATIVE_ADDRESS_ENCYCLOPEDIA_CENSUS.json)

The 101 conflict signatures have [shared dependence across articles](ENCYCLOPEDIA_CONFLICT_DEPENDENCE.md). Model-blind thinning retains 50 article-disjoint pairs with no observed conflicting signature linking pairs. The full-panel all-byte analysis and conflict-specific pair analysis use different sampling units.
