# How much does a long reference prefix hurt with the evidence fixed?

Start from all 232 frozen annotated 1K MuSiQue inputs. Add exactly 7,168 active reference tokens beneath the existing earlier-reference heading. Use only the already audited distractor source stream and place it before all original reference tokens and candidate passages. Assert that deleting the insertion recovers the entire original 1K token buffer token for token. The candidate documents, native support labels, local context near the question and 24-token generation limit stay identical. Padding changes total active length and absolute positions. Original short prompts and the fixed full 20-passage benchmark remain separate comparators.

Evaluate the same three balanced generation checkpoints with both Flash and protected attention. The primary is the decrease in protected intact exact match from the original 1K annotation context to the padded 8K version. Require a difference of at least five points, a positive paired family-bootstrap lower 95% bound, and two positive seeds. Also report word F1, both-version exact, incomplete rejection and reader timings. Compare the paired loss of accuracy under Flash and protected to assess whether the protected shortlist amplifies the sensitivity. Keep annotations confined to selection of the identical candidate sets in both widths. [Reference reader](COMPACT_RETRIEVE_READ.md#matched-protected-hpg-generation) · [Witness audit](NATIVE_DISPLAYED_WITNESSES.md#held-out-native-replay) · [Fixture](../../scripts/prepare_kam_compact_width.py) · [HPG runner](../../scripts/eval_kam_compact_width.py)

HPG CPU job 53323424 removed the added prefix from all 232 long token buffers and reproduced their exact frozen 1K inputs. The unchanged candidate coverage, tokenizer, input hashes and insertion position were pinned before evaluation. [Prepared fixture audit](../../results/general_benchmarks_evidence_loss/compact-width-padding-manifest.json)

## Matched HPG results

| Reader | 1K intact EM | 8K intact EM | 1K joint | 8K joint | Intact EM loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 27.30% | 11.78% | 17.53% | 8.62% | 15.52 points [9.28, 22.22] |
| Flash | 41.09% | 36.78% | 20.98% | 17.53% | 4.31 points [−1.68, 10.17] |

The protected width effect passed its +5-point criterion, with losses of 13.79, 14.66 and 18.10 points across the three seeds. Protected lost **11.21 points [4.68, 18.04]** more intact EM than paired Flash. The protected joint score fell by **8.91 points [3.03, 15.23]** and false intact rejection rose from 31.03% to 53.74%. At three hops, protected intact EM moved from 22.99% to 7.47%, while Flash moved from 32.18% to 29.31%. These results isolate the added active reference prefix and the absolute position change of the original suffix. They apply to the frozen adapter, prompt and protected route, with identical local candidate evidence.

The padded synchronized B4 generation median was 6.56 s for protected and 8.91 s for Flash. These measurements include repeated prefill and reflect how many tokens each policy generated. The quality difference accompanies that realized throughput. [Paired metrics and timing](../../results/general_benchmarks_evidence_loss/compact-width-padding-summary.json) · [45 numeric training and evaluation receipts](../../results/general_benchmarks_evidence_loss/compact-width-padding-outcomes.json.gz) · [Paired scorer](../../scripts/summarize_kam_compact_width.py)
