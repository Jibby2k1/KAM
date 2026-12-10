# Rank growth with the original optimizer history

Preserving AdamW moments removed the large restart shock, and
gradient-aligned growth still missed its 512-update development test.
The original training replay recovered exact archived development scores
across all three seeds. A literal checkpoint save/load produced the
same first-step weights as the live optimizer. The original parameters
advanced to step 2,049 and the new directions started at step one.

| Control | Development gain from aligned growth (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Random growth | −0.00198 | [−0.00583, +0.00164] |
| No growth | −0.00140 | [−0.00601, +0.00255] |

All three arms see the same continuation stream and raw-byte budget.
The no-growth model's loss moved from 2.72486 to 2.72482 on the first
warm step. In the earlier matched restart, that corresponding step
raised mean loss from 2.72486 to 2.86017. Their final loss values after
512 updates were 2.67674 warm and 2.67833 restarted. The warm
comparison preserves the practical distinction between an insertion
that leaves predictions unchanged and an addition the model comes to use.

At 512 updates the appended block is still geometrically distinct.
The mean smallest coefficient-space angles are 80.3° for input and
72.9° for output under aligned growth. Removing the new block raises
development loss by 0.00339 bits per byte. Removing the original block
raises it by 1.224. The directional initialization helped the earlier
one-step fit-audit test, and the continuing training uses a change
in the whole model with AdamW and preserved moments.

![Warm-growth learning trajectories and effective output rank](../demo/warm-rank-growth.png)

The development panel covers 128 hosts and 169,468 bytes. HPG array
55041319 completed three paired seeds. An independent difference-first
bootstrap reproduced both confidence intervals.
[Scores and checkpoint receipts](warm-rank-growth-aggregate.json)
