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
