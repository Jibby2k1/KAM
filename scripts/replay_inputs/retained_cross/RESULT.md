# A little independent memory corrects hard retention in small decoders

When a model keeps one memory record across tokens, seeing the first token can rule out all records that supply the correct next token. We tested a fixed correction chosen on already-opened development text. Keep 31/32 of the hard-retention prediction and mix in 1/32 of a prediction that draws its successor independently. Both use the same cache gate and both old token marginals. No model or coefficient fits on held text. [Frozen protocol](PROTOCOL.md) · [Development dose pilot](backoff-dev.json) · [Fit and data lock](lock.json)

## A frozen read on new text

The holdout contains **98,304** scored GPT-2 subwords. It covers all eight regular 2025 Bank of Canada Governing Council announcements and three project-held books, *Frankenstein*, *The Call of the Wild*, and *Bleak House*. The input preserves the order of the article body or intact book passage. Exact overlap checks found zero held windows matching the earlier scored subword tapes or the original training and development documents at 129 tokens. Shared shorter language and templates may remain. [Source and chronology receipt](source-receipt.json) · [Canadian articles](canada-urls.txt) · [Bank of Canada archive](https://www.bankofcanada.ca/publications/summary-governing-council-deliberations/) · [Shelley](https://www.gutenberg.org/ebooks/84) · [London](https://www.gutenberg.org/ebooks/215) · [Dickens](https://www.gutenberg.org/ebooks/1023)

| Model and held cohort | Targets | Hard-retention PPL | Backoff PPL | Backoff gain over hard retention | Backoff gain over independence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small decoders, Canada | 12,288 | 615.92 | 613.63 | 0.00363 [0.00096, 0.00659] | 0.02474 |
| Small decoders, pooled books | 86,016 | 669.87 | 665.41 | 0.00661 [0.00549, 0.00778] | 0.01734 |
| Frozen DistilGPT-2, Canada | 12,288 | 30.33 | 30.33 | −0.00010 [−0.00027, 0.00012] | 0.01328 |
| Frozen DistilGPT-2, pooled books | 86,016 | 46.15 | 46.15 | −0.00004 [−0.00012, 0.00006] | 0.00827 |

Gains are paired reductions in nats per subword. The small-decoder gains average all four crossed combinations within each of three seeds, while PPL uses the original retained-training decoder and cache. Its Canada gain on that original fit is 0.00372 and its pooled-books gain is 0.00667. Intervals resample meetings or intact 4,096-token book blocks, stratified by book when pooled, preserving paired seeds. Both small-model cohorts pass all preregistered criteria. Backoff improves over hard retention in each book, though Shelley alone trails pure independence by 0.00057 nats per subword. [Full results](summary.json)

On the 97 Canadian and 716 book targets whose successor exists only in a ruled-out record, the correction saves **0.552** and **0.874** nats per subword in the small decoders. The subgroup uses the observed label to locate the failure mode. Frozen DistilGPT-2 shows much smaller benefits there, **0.028** and **0.023**, with neither primary panel showing a detectable all-token gain. The pretrained comparison uses fixed initialized lexical weights and the prespecified earlier cache gates. Its average extra gate is **1.36–1.49%**, versus **4.10–4.52%** across the small-model cells. Because decoder and gate settings differ, this comparison leaves their separate roles in the scale difference open. Record identity itself still helps frozen DistilGPT-2 over same-gate independence. [Held mechanism and state statistics](summary.json)

![Small- and pretrained-model backoff effects, tail corrections, and crossed loss contributions](../../../docs/demo/media/retained-cross.png)

## Which learned part changes the outcome?

Within each seed we cross the original retained and independent decoders with both sets of four learned cache scalars. To compare fitted components, use the same independent read in all four cells. Let $L_{xy}$ denote loss with decoder fit $x$ and cache fit $y$, where the fitting rule is indexed by $i$ or $r$. Changing the decoder first gains $L_{ii}-L_{ri}$, and changing it last gains $L_{ir}-L_{rr}$. Average those two contributions for the decoder, and do the analogous calculation for the cache. Their sum is exactly $L_{ii}-L_{rr}$.

| Cohort | Decoder contribution | Cache scalar contribution | Difference between intervention orders |
| --- | ---: | ---: | ---: |
| Canada | 0.00276 [0.00175, 0.00374] | 0.00081 [0.00040, 0.00126] | −0.000009 |
| Pooled books | 0.00962 [0.00834, 0.01093] | 0.00048 [0.00028, 0.00069] | −0.000019 |

Decoder contributions change sign across seeds. On pooled books they range from **−0.01512 to +0.04012**, while all three cache contributions are positive and below **0.00068**. Candidate vectors move a mean **0.0238–0.0256** in total variation when the cache donor changes. Only **0.85–1.30%** of active rows switch their highest-weight candidate. These are fixed-checkpoint interventions. They identify where the fitted differences enter prediction, and leave the causes of the decoder differences during training unresolved. [Crossed table](summary.json) · [Lean decomposition](CrossedRead.lean) · [Axiom audit](lean-verification.txt)

## Reproduction and checks

The source audit rechecks 543,897 eligible successors and 704 brute causal-prefix and future-edit fixtures. Unsupported predictions are exactly equal across all three extension rules. Four UF DSI L4 tasks in HPG job **54368677** complete in 7 seconds per seed and 20 seconds for the pinned stronger model. CPU reaggregation of the scored arrays repeats byte for byte. Three Lean statements certify the crossed decomposition and its order dependence. [HPG receipts](job-receipt.txt) · [CPU replay](cpu-replay.txt)

Put the Canadian articles from the roster under the raw directory as their announcement dates with an HTML extension. Add the Gutenberg texts as 84.txt, 215.txt, and 1023.txt. Copy the protocol and Canadian URL list to the run directory. Use the trained checkpoint directory, source inputs and pinned tokenizer from the [joint experiment](../retained_joint/RESULT.md). Put the [pinned DistilGPT-2 model files](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa) under the run's model directory and use the archived development pilot in the joint run directory. From this script directory run:

```sh
export PYTHONPATH=../retained_joint:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python score_cross.py fixture
python prepare_cross.py "$run" "$joint" "$tokenizer" "$original_openstax" "$additional_openstax" "$occurrence" "$experts" "$span" "$modern"
for arm in 881431 881449 881461 pretrained; do
  python score_cross.py "$arm" "$run" "$joint" --device cuda
done
python summarize_cross.py "$run"
python plot_cross.py "$run" "$run/retained-cross.png"
```
