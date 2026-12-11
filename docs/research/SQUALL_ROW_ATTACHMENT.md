# Can a table reader follow a value when it changes rows?

A bag of column values can tell a reader that two names appear. The question may ask which name belongs to one specific row. Those are distinct pieces of information. A useful retrieval score must represent the attachment to the requested row.

| Record | Original | Genuine swap | Unrelated swap |
| --- | --- | --- | --- |
| Requested row | Ada | Bea | Ada |
| Donor row | Bea | Ada | Bea |
| Unrelated row 1 | Cal | Cal | Dee |
| Unrelated row 2 | Dee | Dee | Cal |

The column multiset is identical in every world. The answer to the same question changes to Bea only in the middle column. Suppose the reader first computes the sum of independent encodings of each cell, then scores the two answers using just that sum and the unchanged question. Its input is identical after both swaps. It cannot assign opposite signed margins to the original and genuine worlds. This limitation holds for any invariant representation, while the checked theorem states it for the additive summary.

A tied option read can represent the needed distinction. Write $v$ for the value attached to the requested row and score candidate $y$ by $-(v-y)^2$. The margin for right over left negates if their positions swap. For distinct scalar candidates $a,b$, requesting the row that currently stores $a$ gives margin $-(a-b)^2$. Moving $b$ into the requested row gives $+(a-b)^2$. Swapping unrelated rows leaves the queried value and the margin unchanged. This is a representability example. The example describes what the score can express. Identifying the mechanism in a pretrained reader requires evidence from its behavior and activations. [Lean proof](RowAttachment.lean) · [Axiom audit](RowAttachment.audit)

## Why confidence cannot repair an invariant read

If the two worlds are equally likely and the reader's input stays identical, it assigns the same probability $p$ to the same candidate in both worlds. One world needs that candidate, while the other needs its alternative. Their average loss is $-[\log p+\log(1-p)]/2$. Since $p(1-p)\leq 1/4$, this loss has a sharp floor of $\log 2$, attained at $p=1/2$. An ideal scorer with the requested row attached resolves the label in both worlds. Changing the temperature of the invariant scorer cannot recover that information. [Lean loss bound](SwapLogLoss.lean) · [Axiom audit](SwapLogLoss.audit)

## Independent source and aligned interventions

Use the original natural questions and tables of WikiTableQuestions with the human-annotated SQUALL SQL. Restrict to a single equality lookup with a unique exact result. Audit all WikiSQL catalogue splits for overlapping article IDs, normalized article titles and normalized complete tables. This is a source-disjoint project evaluation within Wikipedia. The Llama base model's earlier exposure to the public documents is unknown. [WikiTableQuestions paper](https://aclanthology.org/P15-1142/) · [SQUALL paper](https://aclanthology.org/2020.findings-emnlp.167/)

Select one question per page. Both the genuine change and the placebo exchange two cells in the answer column. All worlds contain the same two answer strings, every unedited token keeps its original position, and the two swaps change the same number of tokens in all scored input forms. Execute the registered lookup on each edited table to verify that only the genuine edit changes the answer. The stricter position check removes between-cell token shifts found in the first model-free audit. It leaves 8 format-canary and 91 evaluation articles, with 2–10 changed tokens per intervention. The source audit and final admission were sealed before any held scoring. [Source audit](SQUALL_SOURCE_AUDIT.json) · [Sealed panel admission](SQUALL_PANEL_ADMISSION.json)

## Held transfer across readout and attention

The 91 held articles and three frozen readers yield 273 article–checkpoint comparisons per arm. A genuine pair counts only when both option orders are correct before and after the answer changes.

| Attention | Native genuine pair | Tied genuine pair | Native all three worlds | Tied all three worlds |
| --- | ---: | ---: | ---: | ---: |
| Protected | 237/273 | 248/273 | 234/273 | 248/273 |
| Flash | 255/273 | 264/273 | 253/273 | 264/273 |

The tied readout improves protected by **4.0 [−1.8, +9.9] points** and Flash by **3.3 [−1.8, +8.8] points**, with paired 97.5% intervals from the prespecified article bootstrap. The difference between those gains is **+0.7 [−2.9, +4.8] points**. Tied mean absolute sham drift is 0.144 logits for protected and 0.129 for Flash, above the 0.10 limit. Both arms miss the advancement gate. Candidate-only and question-only process identical visible inputs across the two answer-opposite worlds and get zero genuine pairs. [Paired transfer results](SQUALL_READER_TRANSFER_RESULTS.json)

![Both-world answer margin geometry](../demo/squall-margin-geometry.png)

Positive margins on both axes correspond to following the fact swap in both option orders. A small number of exact ties share bins touching the zero axes. The strict counts in the titles exclude ties. The figure uses counts and places the lowest and highest tail bins at the chart edges. [Aggregate bins](SQUALL_MARGIN_GEOMETRY.json)

## Where the answer direction appears

In 24 hash-selected articles, track the difference between the two independently rendered candidate residuals and measure how it changes from factual to edited tables. The genuine swap changes which candidate the queried row supports. The matched placebo swaps unrelated cells. Pool three paired frozen checkpoints.

![Causal row-swap residual response by layer](../demo/squall-residual-response.png)

The genuine-minus-sham projection onto the frozen Yes-minus-No readout is near zero at block 8. By block 16 it is +0.281 logits for protected and +0.289 for Flash, rising by block 24 to +1.434 and +1.537. After the final norm it reaches **+5.918 [4.666, 7.119]** and **+6.342 [5.306, 7.377]**. The same projection on a fixed signed coordinate permutation remains small. The full residual also moves more after genuine edits. Earlier block projections are correlational, and the final normalization changes the residual scale. These measurements support functional use of row attachment under the input intervention in both attention settings. Relative accuracy and general pretraining performance remain separate questions. [Layer-wise trace and paired intervals](SQUALL_RESIDUAL_TRACE_RESULTS.json)

## Does the residual carry the answer?

Transplant only the last token's hidden state from the other table world for the identical candidate. The recipient retains its own table and all other token states. Compare with two interventions of the same delta size, one that permutes coordinates and signs and one that takes the direction from an unrelated-cell edit. Restore in both directions to test both sufficiency and necessity of the state under these replacements.

| Attention | Recipient world | Donor advantage over permuted delta | Donor advantage over unrelated-cell delta | Follows donor among competent pairs |
| --- | --- | ---: | ---: | ---: |
| Protected | Original | 4.83 [3.83, 5.86] | 5.25 [4.05, 6.51] | 68/68 |
| Protected | Answer changed | 4.83 [3.83, 5.86] | 5.12 [3.99, 6.31] | 68/68 |
| Flash | Original | 5.15 [4.29, 6.04] | 5.81 [4.71, 6.98] | 72/72 |
| Flash | Answer changed | 5.16 [4.32, 6.05] | 5.63 [4.63, 6.66] | 72/72 |

Block 24 was the prespecified interior site. The contrasts above are in logits with paired 95% article intervals. The block-24 self transplant reproduces the unedited score exactly. Among competent pairs, the two alternatives flip at most three of 68 protected comparisons and zero of 72 Flash comparisons per direction. All four primary tests pass. Block 8 changes the score by at most 0.014 mean logits in either direction, and block 16 transfers both answers in 66–67 of 68 protected pairs and all 72 Flash pairs. Block 32 reproduces the donor readout exactly by construction of the final-token replacement. The full transplantation tests an opened 24-article mechanism panel and uses both isolated candidate reads. Its causal claim concerns the transplanted state. [Controls, denominators and seed-paired results](SQUALL_CAUSAL_PATCH_RESULTS.json)

![Donor and control effects by layer and direction](../demo/squall-causal-patch.png)

[Follow-up on a fitted rank-one and rank-four answer subspace on separate intervention articles](SQUALL_SUBSPACE_TRANSFER.md)
