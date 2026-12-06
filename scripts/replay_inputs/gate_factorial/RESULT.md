# The decoder's current prediction explains more than changing the memory gates

A 3.125% fallback from hard retained memory to independent memory helped small from-scratch decoders. Its benefit on frozen DistilGPT-2 was near zero in the earlier comparison, where the backbones also used different cache weights. Here we intervene on both factors separately. Every cell sees the same candidates, normalized lexical weights, subword windows and correct-token target. Three inherited trained small decoders and the pinned DistilGPT-2 provide frozen local probabilities. No weights are fitted on held text. [Earlier comparison](../retained_cross/RESULT.md) · [Registered design](PROTOCOL.md) · [Frozen inputs](lock.json)

For a fresh read, mix the local decoder with retrieved tokens at fraction $g$. At the next position, multiply the posterior probability that the previous token came from memory by a second coefficient $\eta$. We cross the earlier pair $(g,\eta)\approx (0.03325,0.31604)$ with the approximate small-model pair $(0.086,0.294)$ and their off-diagonal combinations. For the local predictor swap, the two positions can receive probabilities from different decoders. This is an intervention on a specified algorithm with fixed locations and coefficients.

## Fresh text confirms the limit of a gate-only correction

| Held cohort | Scored subwords | DistilGPT-2 earlier gates | DistilGPT-2 small-model gates | Small decoder, small-model gates | Effect of gate swap on DistilGPT-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 FOMC minutes | 12,288 | −0.00047 [−0.00059, −0.00036] | −0.00045 [−0.00059, −0.00030] | +0.00466 [0.00181, 0.00804] | +0.000028 [−3.0×10⁻⁷, 0.000061] |
| Books, pooled | 129,536 | +0.00051 [0.00028, 0.00076] | +0.00068 [0.00043, 0.00096] | +0.00693 [0.00591, 0.00797] | +0.00017 [0.00012, 0.00022] |

Each cell reports the change from hard retention to the fixed 3.125% backoff in nats per subword, positive for lower loss. The intervals pair the conditions within meetings or intact 4,096-token book blocks, holding the three paired small-decoder seeds fixed. The gate swap fails both registered criteria in both primary cohorts. The stronger decoder gets a small benefit on Verne and Dumas and loses on the 2021 minutes. The larger fresh-cache fraction can still improve the stronger decoder's absolute perplexity. For example, hard-retention perplexity moves from **27.35 to 26.58** on the minutes and **37.69 to 37.02** on books between the two gate pairs. That improvement is a distinct treatment from adding backoff. [All crossed cells, absolute scores and subgroup losses](summary.json)

The fresh set consists of eight 2021 meetings, 70 Verne blocks and 183 Dumas blocks. No exact 129-token evaluation window matches the training and development roles or earlier project-scored tapes. The books were not used to train the small decoders. The frozen pretrained model may have seen those archival works. The minutes postdate its pinned checkpoint. [Source and overlap audit](source-receipt.json) · [Federal Reserve calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Verne](https://www.gutenberg.org/ebooks/1268) · [Dumas](https://www.gutenberg.org/ebooks/1184)

![Dose response for the backoff and crossed attribution of its gain](../../../docs/demo/media/gate-factorial.png)

## Which local probability matters?

At the small-model gates shared across both decoders, the small model's backoff gain is larger by **0.00511** on the minutes and **0.00625** on books. Swapping only the **current** local predictor accounts for **0.00440 [0.00188, 0.00742]** and **0.00523 [0.00444, 0.00604]**, averaging both orders of the current and previous swaps. Swapping only the **previous** local predictor accounts for **0.00071 [0.00023, 0.00119]** and **0.00102 [0.00084, 0.00121]**. The two terms add exactly to the expert difference. The earlier gate pair shows the same ordering. The previous predictor controls the posterior memory gate. The current predictor supplies the background probability that remains when the retained record gives little support. This explains why simply transplanting the gates does not recreate the same backoff response.

## A mathematical test for whether any fixed backoff can help

Let $R$ and $I$ denote the hard and independent predictions' respective probabilities on the observed token under exactly the same gate. Mixing fraction $a$ of independence changes log loss by a gain of $\log(1+a(I/R-1))$. Its derivative at zero is $I/R-1$. For positive arguments, $\log(1+x)\leq x$. Hence if the mean derivative on a finite collection is nonpositive, **every positive shared backoff fraction fails to improve its mean log loss on that collection**. Lean checks the derivative, tangent bound and finite-sample consequence. [Lean proof](BackoffSlope.lean) · [Axiom audit](lean-verification.txt)

On these 2021 minutes the stronger model's mean derivative is **−0.01486** under the earlier gates and **−0.01372** under the approximate small-model gates. The finite-sample condition applies to both. Pooled books have a positive derivative and a small attainable gain. This is a property of these frozen predictions and cohorts. It leaves open a prefix-dependent rule that can recognize when the current prediction has weak coverage. The held dose curves describe the decision surface. They were not used to select a dose.

## Replay

The GPU stage captures only the correct-token local log probability before applying any cache rule. All four UF DSI L4 tasks in job **54369520** finished successfully. CPU scoring repeats byte for byte from all four captures and the original tapes. The held tape audit checks **816,599** successors and **1,044** brute-prefix and future-edit fixtures. All unsupported positions equal the fresh baseline exactly. [Slurm receipts](job-receipt.txt) · [CPU replay](cpu-replay.txt)

Use the raw 2021 meeting pages listed in the source receipt and the two Gutenberg files under their numeric names in the raw directory. Use the same GPT-2 tokenizer and original OpenStax documents as the [joint experiment](../retained_joint/RESULT.md). Copy the protocol into the run directory and place the pinned DistilGPT-2 files under its model directory. From this script directory:

```sh
export PYTHONPATH=../retained_cross:../retained_joint:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python prepare_gate.py "$run" "$joint" "$cross" "$tokenizer" "$original_openstax" "$additional_openstax" "$occurrence" "$experts" "$span" "$modern"
for arm in 881431 881449 881461 pretrained; do
  python capture_local.py "$arm" "$run" "$joint" --device cuda
done
python analyze_gate.py "$run"
python plot_gate.py "$run" "$run/gate-factorial.png"
```
