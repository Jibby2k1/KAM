# Does moving earlier evidence closer recover 8K retrieval?

At 8K, pinning the annotated earlier passage increased access without a clear overall effect on mirrored retrieval. Move that same passage next to the candidate endpoints while holding the token multiset, prompt length, question, answer order and filler fixed. This measures the effect of placement under each runtime with the earlier evidence explicitly supplied.

## Paired protocol

- Reconstruct the 128 held-out MuSiQue and 128 HotpotQA questions at both 4K and 8K. Use the same question and endpoints at their original token positions. Put the same early evidence and background sections after the question in either order. Keep each heading attached to its content and preserve the inner order of the native distractor tokens. Verify exact token multiset equality and identical prefix and suffix IDs before inference.
- Use three frozen Llama checkpoints with Flash, protected shortlisting, and the final-256 Flash policy. This derived prompt uses longer section headings to leave room for the same filler prefix at both placements. Both placements are scored in the new layout.
- Compare mirrored A/B accuracy and signed margin for nearby versus earlier evidence, including linked and unlinked distractors. Estimate the paired difference between each sparse policy's positional effect and Flash's, with article-family intervals conditioned on the three seeds.

## Verified placement effects

The early passage ended roughly 3,930–3,954 tokens from the choice at 4K and 8,024–8,050 tokens away at 8K. The nearby placement ended roughly 250 tokens from the choice at both widths.

| Heldout | Width | Flash near − early | Protected near − early | Final-256 near − early |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 4K | −10.68 [−19.53, −1.56] | +9.64 [+1.30, +18.23] | −4.69 [−11.20, +1.82] |
| HotpotQA | 8K | +1.04 [−6.25, +8.33] | +4.95 [−3.39, +13.28] | +0.52 [−8.85, +9.90] |
| MuSiQue | 4K | +0.52 [−5.99, +7.09] | +7.55 [0.00, +15.08] | −1.82 [−8.66, +4.91] |
| MuSiQue | 8K | +8.07 [−0.78, +16.93] | +3.65 [−6.25, +13.49] | +7.55 [+0.51, +14.73] |

Values are percentage-point changes with paired 95% intervals. The 4K HotpotQA placement effect was **20.31 points larger for protected than Flash** [+8.33, +32.29]. At 8K, the paired placement interaction versus Flash included zero for both protected policies and both corpora. The ordering change can therefore improve the protected policy on specific tasks, and the measured 8K results leave a general placement benefit unresolved.

[Linked and unlinked replay](../../results/general_benchmarks_system_nov28/position-summary.json) · [Frozen token audit](../../results/general_benchmarks_system_nov28/position-manifest.json) · [Raw outcomes](../../results/general_benchmarks_system_nov28/position-outcomes.json.gz)
