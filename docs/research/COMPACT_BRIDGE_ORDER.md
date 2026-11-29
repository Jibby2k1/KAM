# Does bridge order change compact multihop generation?

Use the same four candidate passages from the annotated MuSiQue selector. Put selected background documents first, then the annotated supporting passages. Hold the terminal supporting passage at the end when available. Compare earlier links in chain order with the same earlier links in reverse order. The exact source occurrences, token bag, prompt, short answer format, model, context length and generation limit are matched. Changing only preceding evidence order probes sensitivity to how the supplied evidence can be composed. Annotation supplies the ordering as a diagnostic. It adds no text, marks no spans and introduces no answer string.

The test uses all 58 held-out three-hop native pairs and runs the same three balanced-training checkpoints under Flash and protected at 1K. The complete and incomplete labels stay fixed. Require equality of token multisets for both variants on all prepared pairs, no input change on the two-hop control, and a non-identical intact prompt on all 58 three-hop cases. Score the 58 three-hop intact contexts' EM as the final outcome. The protected effect criterion is ≥5 points with a positive paired family-bootstrap lower 95% bound and ≥2 positive seeds. Also report F1, incomplete rejection, both-version exact correctness, and actual output lengths and timing. The test is a held-out diagnostic on a previously used benchmark panel. [Original annotated reader](COMPACT_RETRIEVE_READ.md#matched-protected-hpg-generation) · [Preparation](../../scripts/prepare_kam_compact_bridge_order.py) · [GPU evaluator](../../scripts/eval_kam_compact_bridge_order.py)

Whole-body BPE changed the token multiset on one incomplete context at the preparation gate. Before evaluating models, the protocol was amended to encode the headers, separators and each passage independently using the same frozen tokenizer. This isolates the reading-order intervention at the token level and applies equally to both arms. The original compact benchmark retains its original whole-body tokenization.

HPG CPU job 53322300 verified all 232 token multisets and the 116 identical two-hop controls. It also confirmed a real swap on all 58 three-hop intact inputs. The manifest was frozen before GPU evaluation. [Verified fixture audit](../../results/general_benchmarks_evidence_loss/compact-bridge-order-manifest.json)

## Matched HPG results

| Reader | Swapped intact EM | Chain intact EM | Chain minus swapped | Swapped joint | Chain joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 38.51% | 33.91% | −4.60 points [−13.44, 3.28] | 18.97% | 12.64% |
| Flash | 35.63% | 33.33% | −2.30 points [−5.75, 0.58] | 16.67% | 13.79% |

The protected EM criterion failed. In the secondary joint metric, chain order was lower by 6.32 points [−13.11, −0.61] with protected attention and 2.87 points [−6.11, −0.56] with Flash. Each reader reproduced the numeric outputs on all 123 seed-context comparisons whose incomplete tokens did not change. The swap is evidence that passage order can affect this reader. It provides no evidence that putting the links in logical order improves implicit multi-hop processing. [Paired metrics and latency](../../results/general_benchmarks_evidence_loss/compact-bridge-order-summary.json) · [21 numeric receipts](../../results/general_benchmarks_evidence_loss/compact-bridge-order-outcomes.json.gz) · [Matched replay](../../scripts/summarize_kam_compact_bridge_order.py)
