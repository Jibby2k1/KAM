# Separating answer evidence from option order

Read each question with the options in both orders and sign each margin so a positive number favors the correct answer. With signed margins $s_1,s_2$, their average $c=(s_1+s_2)/2$ measures order-averaged support. Their half-difference $d=(s_1-s_2)/2$ measures order sensitivity. The weaker margin is $c-|d|$. Both readings are correct exactly when $c>|d|$.

For example, $c=1.2$ and $d=0.9$ give a weaker margin of 0.30. Halving both numbers lowers the order penalty to 0.45 and also lowers the weaker margin to 0.15. The squared order penalty can reward a change that loses answer evidence. [Lean algebra](PairedChoice.lean) · [Constant offset optima](OrderOffset.lean) · [Axiom audit](paired-choice-lean.txt)

## Learned choice margins

On the same frozen protected reader, a question vector and option embeddings feed matched 66-parameter dot and SiLU heads. Training uses 64 2Wiki families, checkpoint selection uses 16 other families, and evaluation uses 48 additional families plus 48 independent-dataset WikiSQL edit families. Earlier reader studies used both datasets. The heads fit only their designated 2Wiki roles. Each count pools the same three reader checkpoints.

| Readout | 2Wiki both orders / 144 | WikiSQL factual and changed, both orders / 144 |
| --- | ---: | ---: |
| Frozen protected reader | 54 | 86 |
| Dot, ordinary loss | 57 | 77 |
| SiLU, ordinary loss | 54 | 80 |
| SiLU, paired order penalty | 53 | 76 |
| Scale-one learned offset | 52 | 84 |
| Two-pass exchange average | 83 | 100 |

On 2Wiki, paired SiLU reduces the mean absolute order term from 0.796 to 0.427 logits and also reduces mean answer evidence from 0.751 to 0.371. Its WikiSQL weakest margin drops 0.485 logits versus the frozen reader, with a paired 95% interval of [−0.693, −0.273]. Constant and learned scale-one offsets preserve the average answer evidence and miss their decision rules. All full-vocabulary logits on the 64-token-per-seed PG19 bypass check stay exact. This check verifies the frozen ordinary language path. [Learned heads](PAIRED_ORDER_RESULTS.json) · [Constant offsets](PAIRED_ORDER_OFFSET_RESULTS.json) · [Learned scale-one offsets](PAIRED_ORDER_DISTILL_RESULTS.json)

## Independently score each candidate

The tied readout assigns each answer a yes/no margin under the same question and evidence. It subtracts the two scores to pick an option. Swapping answer order negates that difference by construction. This takes two separate contextual reads. Independent reversed-prompt canaries passed in both formats.

| Frozen readout | 2Wiki both orders / 144 | WikiSQL factual and changed, both orders / 144 |
| --- | ---: | ---: |
| Protected isolated | 84 | 97 |
| Flash isolated | 92 | 119 |
| Candidate only, with question and evidence withheld | 74 | 0 |
| Archived protected reader | 54 | 86 |

Isolated Flash beats the archived reader by 26.4 [14.6, 38.9] points on 2Wiki and 22.9 [11.1, 34.7] on WikiSQL. WikiSQL factual and changed each score 131/144 across both orders. The reader misses its advancement rule. The 2Wiki advantage over the candidate-only control has an interval from −3.5 to +29.2 points, and the mean WikiSQL sham movement is 0.125 logits against a 0.10 limit. These are mechanism results on opened datasets. [Family-paired aggregates](ISOLATED_CHOICE_RESULTS.json)

## Ordinary language and shorter lexical cues

On the same 16 opened PG19 books across three readers, shortening the exact suffix cue from four tokens to two increases availability from 41 to 567 of 2,048 targets per seed. On RTX the two-token cue lowers perplexity from 13.668 to 13.642. It beats its same-mass background by 1.03 [−0.09, 2.04] millinats per token and the four-token cue by 1.01 [−0.06, 2.01]. It misses the paired confidence criterion. The larger candidate supply helps only if the historical match carries the appropriate next-token value. [Book-paired aggregates](PG19_CUE_WIDTH_RESULTS.json)

## Which cells does the isolated reader depend on?

In all 48 opened WikiSQL factual families, within the same isolated Flash reader, replace either the answer-bearing span or an equally long unrelated span by the same repeated token. Every other token keeps its original position. All three checkpoints exactly replay the intact answer margins. The corresponding numbers correct are **131/144 intact, 93/144 with the answer-bearing cells masked, and 127/144 with unrelated cells masked**.

The signed margin is **1.927 [1.491, 2.382] logits** higher under unrelated-cell masking than under answer-cell masking. The paired family interval excludes zero, and all three seeds improve by at least 1.60 logits on that contrast. The 23.6-point accuracy gap passes the frozen masking rule. This demonstrates dependence on the answer-bearing values under the controlled intervention. The separate natural-edit sham remains above its tolerance. All three GPU jobs ran at the same device type across SPS, Harley and Bala, with reduction on DSI. [Causal masking aggregates](ISOLATED_WIKI_CAUSAL_RESULTS.json)

[Follow-up on row attachment, with checked limits and a disjoint table audit](SQUALL_ROW_ATTACHMENT.md)
