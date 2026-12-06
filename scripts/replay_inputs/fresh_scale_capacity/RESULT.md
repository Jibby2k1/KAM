# Fresh tests of score transfer and separate candidate capacities

Widening just the current-token list passed on the new transcripts and the pooled books. Frozen score rescaling helped on the transcripts, but its advantage over the unscaled score was uncertain and the book effect was small. The transcript capacity gain on DistilGPT-2 was concentrated at whitespace targets. It also improved likelihood on spoken prose.

## The registered outcomes

| Frozen comparison | RBA transcripts | Pooled books |
| --- | ---: | ---: |
| GPT-Neo rescaled over unscaled | +0.000208 [−0.000014, +0.000428] | +0.000028 [−0.000034, +0.000090] |
| GPT-Neo rescaled over lexical | +0.000324 [+0.000070, +0.000591] | +0.000056 [−0.000017, +0.000130] |
| GPT-Neo native refit over its lexical fit | +0.000255 [+0.000081, +0.000472] | +0.000042 [−0.000020, +0.000104] |
| Distil current 24, retained 12 over original | +0.046527 [+0.035167, +0.057587] | +0.002602 [+0.001850, +0.003377] |
| Neo current 24, retained 12 over original | +0.002376 [+0.001285, +0.003551] | +0.002476 [+0.001695, +0.003245] |

Positive values are gains in nats per subword. The paired bounds resample whole transcripts or contiguous book blocks, stratifying books by title. Model-specific effects never pool likelihoods between vocab-equivalent backbones. Scaling clears the transcript margin against lexical and beats the score assignment sham. Its paired lower bound over raw transfer crosses zero. The book gain stays below both thresholds, so scaling fails both primary panels. [Decisions and paired seeds](results.json)

## Separate current and retained capacity

On DistilGPT-2 transcripts, widening just the retained list gains **0.008295**, and widening both gains **0.050852** nats/subword. The two effects together fall short of their additive log-loss estimate by **0.003970 [0.000547, 0.009119]**. On the pooled books widening just the retained list gains **0.001082** and widening both gains **0.003692**. The book interaction is unresolved. The current-only gain has a positive interval in each of the three titles separately. In the current-only comparison, the number of eligible retained targets is unchanged. Widening the retained side increases that count from 1,139 to 1,241 in transcripts and from 984 to 1,304 in books. [Factorial and title-level breakdown](source-audit.json)

The headline Distil transcript gain is sensitive to formatting. The post-hold token attribution identifies 3,225 whitespace-only targets, 312 speaker-label targets and 8,751 speech-prose targets using tokenizer offsets. Whitespace contributes **0.041539 of the 0.046527** all-target gain, about **89%**. Speaker labels contribute **−0.000480**. On speech prose the gain is **0.007679 [0.003099, 0.014349]** per target for DistilGPT-2 and **0.002979 [0.001578, 0.004720]** for GPT-Neo. This attributes the change by target type for the observed transcript format. It leaves open what the same model would do on a separately standardized representation of the transcript. [Transcript attribution](transcript-audit.json) · [Course figure](https://www.raulv.dev/KAM/research-archive.html#fresh-scale-capacity)

## What was fixed before collection

The primary transfer uses GPT-Neo local token probabilities and GPT-Neo features, with DistilGPT-2 score coefficients frozen before this study. The scale-corrected arm multiplies the three within-list cosine margins by the previously fixed, label-free factors 68.09, 53.84 and 0.0703. This is the first new-source test of that correction. The native GPT-Neo refit and the unscaled transplant are frozen comparisons. Changing candidate capacity uses one causal 24-slot inventory, with its first 12 slots exactly matching the original extractor. Current and retained branches can then select different widths from that same list. All arms within a backbone share its ordinary predictions.

The test uses **86,016 next tokens** from eight [Reserve Bank of Australia press-conference transcripts](https://www.rba.gov.au/monetary-policy/media-conferences/2025/) with speaker turns intact, and 144 disjoint blocks across [Henry Adams](https://www.gutenberg.org/ebooks/2044), [Mark Twain](https://www.gutenberg.org/ebooks/3177) and [Harriet Jacobs](https://www.gutenberg.org/ebooks/11030). The tokenizer pipelines agree on all 676,900 source tokens. The target-screen found zero exact window overlaps with the specified earlier roles. The linked inventories contain 473,049 narrow and 784,584 wide frozen records. The tape checks include 608 brute-prefix and suffix-edit probes and 304 extra position replays across all candidate-bank fields. [Frozen decision rules](PROTOCOL.md) · [Source receipt and raw hashes](source-receipt.json)

## How the branches interact

Let $F_c$ be the correct-token probability from the fresh local/cache mixture at current capacity $c$, $H_r$ the compatible successor probability from the previous inventory of size $r$, and $g_r$ the posterior gate from that same retained inventory. The cache predicts

$$R(c,r)=(1-g_r)F_c+g_r H_r.$$

Changing only current capacity changes correct-token probability by $(1-g_r)(F_{24}-F_{12})$. The difference between that change at retained width 24 and at width 12 is $(g_{12}-g_{24})(F_{24}-F_{12})$. For example, if widening the current list adds 0.04 to the fresh probability and widening the retained list raises the gate from 0.10 to 0.20, the current-list benefit falls from 0.036 to 0.032. The interaction in probability is −0.004. The measured interaction in log loss uses a different scale. With only inactive padding in a 24-slot bank, the four cells reproduce the same predictions to floating-point tolerance on 12,288 already opened ECB tokens. Lean checks the probability identity, its bounds, and the zero-retained-gate case. [Lean proof](CrossCapacity.lean) · [Verification](lean-verification.txt) · [Inactive-slot fixture](cell-fixture.txt)

## Reproduction

Use the same [crossing checkpoint and model files](../contextual_portability/RESULT.md) and its inherited lexical and contextual replay dependencies plus the opened fit and source packages. The paths in the manifest refer to the original prior roles documented there. Obtain the new raw files using the roster and use filenames matching the receipt, with the eight date strings as transcript filenames.

```bash
export PYTHONPATH="../contextual_portability:../regime_matched_successor/transfer:../regime_matched_successor:../contextual_successor:../contextual_successor/fresh:../contextual_successor/history_dose:../conditional_successor:../gate_factorial:../common_pretrained_identity:../retained_joint:../retained_cross:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prepare_capacity.py "$prior_root" "$context_run" "$regime_run" "$port_run" "$run"
python score_capacity.py "$prior_root" "$regime_run" "$port_run" "$run" "$run/results.json"
python source_audit.py "$run/results.json" "$run/source-audit.json"
python transcript_audit.py "$prior_root" "$run" "$run/transcript-audit.json"
python plot_capacity.py "$run/results.json" "$run/fresh-scale-capacity.png" --transcript "$run/transcript-audit.json"
```

Run `fresh_capacity.sbatch` between preparation and scoring. Supply the paths to the two pinned checkpoint directories and retain each capture receipt. Only the original score vectors and predefined scale corrections are applied. [HiPerGator receipts](job-receipt.txt) · [CPU result replay](cpu-replay.txt)
