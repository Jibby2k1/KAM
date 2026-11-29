# Does direct generation training transfer to native incomplete MuSiQue contexts?

Repeat short answer and abstention generation using 116 frozen MuSiQue-Full development questions. Use each publisher's complete and incomplete 20-passage candidate list in the original order. This generation test uses the previous classification split, but holds it out from all generation fitting by both question and relation family. Rerender the same capped passages with the same short-answer instruction, no supplied choices and the previous question-specific filler stream. Use matching 8K envelopes, 24 greedy output tokens and the exact future-filler invariance check. The canonical answer and aliases come from the pinned development release. [Native source split](NATIVE_SUFFICIENCY_TRAINING.md) · [Matched generation training](ANSWER_ABSTENTION_FIT.md)

Evaluate all three generation fit arms with both readers at the three matched seeds. Require complete checkpoint provenance and all four fixed shards of each arm. Joint correctness requires exact answer on the complete context and the requested abstention on the publisher's incomplete context. Report EM, word F1, exact and relaxed rejection, edited gold-answer emission, and both-version correctness. Report the subset where the terminal passage is retained separately. For protected native transfer, provisionally require +5 joint points against each comparator and lower paired 95% bounds above zero. A publisher's incomplete copy can differ in several passages, so this evaluates native task transfer with the source's labels.

HPG CPU job 53310678 verified all 116 native pairs, including repeated or overlapping normalized document identifiers as separate occurrences in their original positions. It matched the publisher answer and aliases to the original question hashes and audited all supports in the complete contexts. [Native generation manifest](../../results/general_benchmarks_evidence_loss/native-generation-manifest.json)

With the shared GPU queues saturated, the untouched native evaluation tasks were divided by reader policy before any outcome was produced. Prompts, batch boundaries, seeds, scoring and weights remain paired. The protected primary analysis can be released after all 36 protected receipts. Flash reporting requires the corresponding 36 Flash receipts.

## Protected HPG results

All 36 protected evaluation shards completed across the three matched seeds. Two shards on the no-auxiliary arm hit their original wall-time allowances. The audit retained those failure markers and reran the same inputs, weights and generation settings with more time.

| Objective | Intact EM | Intact F1 | Incomplete rejection | False intact rejection | Joint exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| No auxiliary loss | 7.18% | 12.69% | 38.79% | 33.91% | 1.72% |
| Answer only | 11.49% | 16.70% | 0.00% | 0.00% | 0.00% |
| Answer and abstention | 6.32% | 8.63% | 83.62% | 78.16% | 3.45% |

The balanced objective missed the native transfer gate. The joint effect was **+1.72 points [−0.59, 4.30]** versus no auxiliary loss and **+3.45 [1.42, 5.88]** versus answer-only. On the 30 pairs where the incomplete context retained the terminal passage, balanced and no-auxiliary joint scores were both 1.11%. The balanced fit frequently produced the requested abstention in both contexts. The next fixed-decode analysis tests whether a disjoint development cutoff improves this tradeoff. [Protected metrics and subgroup results](../../results/general_benchmarks_evidence_loss/native-generation-protected-summary.json) · [45 numeric training and evaluation receipts](../../results/general_benchmarks_evidence_loss/native-generation-protected-outcomes.json.gz) · [Frozen cutoff](ABSTENTION_THRESHOLD_DECODING.md#frozen-development-choice)

## Completed paired Flash comparison

All matching Flash shards completed, using identical full-native inputs and the same adapter checkpoints.

| Objective | Flash intact EM | Flash intact F1 | Flash incomplete rejection | Flash false intact rejection | Flash joint exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| No auxiliary loss | 10.92% | 17.80% | 59.20% | 45.40% | 3.16% |
| Answer only | 29.60% | 39.83% | 0.00% | 0.00% | 0.00% |
| Answer and abstention | 20.11% | 26.58% | 59.20% | 34.77% | 6.90% |

With balanced supervision, changing only the inference reader from protected to Flash raised intact EM by **13.79 points [7.14, 21.02]** and reduced false intact rejection by **43.39 points [34.72, 51.88]**. Joint accuracy increased by **3.45 points [−0.27, 7.37]** with a lower interval crossing zero. Flash's balanced versus no-auxiliary joint gain was +3.74 points [0.31, 7.47]. All analysis intervals pair question families conditional on the same three seeds. [Both readers and paired intervals](../../results/general_benchmarks_evidence_loss/native-generation-summary.json) · [81 numeric receipts](../../results/general_benchmarks_evidence_loss/native-generation-outcomes.json.gz)
