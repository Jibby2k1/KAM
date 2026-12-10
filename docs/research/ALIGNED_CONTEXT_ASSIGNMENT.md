# Does alignment help match tokens to contexts?

The gradient-aligned compact embedding model lowered next-token loss on fresh
encyclopedia articles. To test whether it better distinguishes which token
belongs in which context, give every checkpoint two contexts and their two
distinct nonspace target tokens. Compare the log score of the actual assignment
with the score of swapping the tokens. We used the same frozen dot-attention
checkpoints and sources as in the earlier loss decomposition.

For example, suppose the actual tokens score 3 and 4 in their respective
contexts, and swapping the tokens gives scores 1 and 2. The actual assignment
wins by `(3 + 4) − (1 + 2) = 4` logit units. Any fixed bias on either token
adds the same quantity to both assignment totals. A fixed offset for either
context also cancels. The resulting loss is the binary log loss of choosing
the observed assignment from the two options. In Lean, we also prove that
if two logit tables agree on every rectangle contrast against a reference
context and token, their difference is entirely a sum of context and token
offsets. [Lean source](ContextAssignment.lean) · [Axiom audit](ContextAssignment.audit)

| Source | Pairs | Gain over random [interval] | Gain over shuffled [interval] |
| --- | ---: | ---: | ---: |
| Web | 47,232 | +0.01013 [−0.00129, +0.02910] | +0.01952 [+0.01531, +0.02353] |
| Congressional reports | 405,354 | +0.01221 [+0.00288, +0.02421] | +0.02913 [+0.00883, +0.05167] |
| Federal Register | 10,884 | +0.01004 [−0.00823, +0.03054] | +0.02603 [+0.01156, +0.04002] |
| UK statutory instruments | 11,083 | +0.00859 [−0.01001, +0.02583] | +0.02068 [−0.00235, +0.04549] |
| Fresh encyclopedia | 10,889 | +0.00032 [−0.02826, +0.02037] | +0.01175 [−0.03743, +0.03916] |
| Fresh books | 11,701 | −0.03012 [−0.06899, +0.00617] | −0.05127 [−0.16719, +0.07134] |

Positive values favor alignment. Only the congressional-report panel resolves
against both parameter-matched controls. The fresh encyclopedia and book
intervals include zero. The fresh encyclopedia result on ordinary prediction
still holds under its original scoring rule. These paired assignments use a
different target and leave the cause of that ordinary loss improvement open.

![Point estimates and simultaneous intervals for the six source panels](../demo/aligned-context-assignment.png)

The diagnostic pairs previously evaluated positions within each source group using
a deterministic hash permutation, excludes space targets and same-token pairs,
and uses identical pairs across the five arms and three seeds. The units are
bits per retained pair. Intervals use paired group and seed resampling with
simultaneous 95% coverage across six sources and two contrasts. HPG job 55032595
completed on a university-wide RTX6000 partition. Independent CPU aggregation
reproduced all 12 estimates and interval endpoints. [Aggregate results](aligned-context-assignment-aggregate.json)
