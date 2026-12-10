# Which embedding side benefits from aligned initialization during training?

Deleting a stored correction changes how a frozen model predicts. Changing
where the model receives aligned initialization before training asks a
different question. We independently chose an aligned or random basis for
each rank-four embedding correction. These choices yield four models with
the same starting logits, because the direction matrices start at zero.
The four models in each seed have the same parameter count, optimizer,
checkpoint schedule, input tape and exposure. We reused the archived
random/random and aligned/aligned fits and trained the remaining two
configurations with the same trainer and hardware.

For each side, the gain is the mean reduction in ordinary next-token loss
from using its aligned basis, averaging over both basis choices on the
other side. The joint gain is the loss reduction from aligning both sides
relative to randomizing both. A positive interaction means the joint gain
exceeds the sum of aligning each side on its own. The two averaged gains
sum to the joint gain. This is the same four-cell identity verified in
Lean for [the frozen replay](ALIGNED_EMBEDDING_CHANNELS.md), applied here to
four trained models.

The paired evaluation uses three seeds, 20,000 source-group and seed
bootstrap draws, and simultaneous 95% intervals over 40 effects. Four
opened sources have scores at 256 updates. All six have scores at 2,048.
The locked rule for an effect to advance required its lower bound to
exceed 0.005 bits per byte on both web and congressional reports at
2,048. The book and encyclopedia panels had already been opened and are
descriptive in this study.

## Training results

At 256 updates, both marginal gains are positive with simultaneous intervals
above zero on all four sources. At 2,048, **only the aligned input basis
clears the locked two-source rule**. The output basis still matters jointly
in some settings. Its interaction with input alignment is positive on
congressional reports, the Federal Register and UK statutory instruments.
The standalone output choice has slightly higher point loss than
random/random on all four original sources at the final checkpoint.

| Source at 2,048 | Aligned input gain [interval] | Aligned output gain [interval] |
| --- | ---: | ---: |
| Web | +0.01689 [+0.01052, +0.02541] | +0.00273 [−0.01057, +0.01562] |
| Congressional reports | +0.02332 [+0.00960, +0.03361] | +0.00832 [−0.00996, +0.02089] |
| Federal Register | +0.01221 [−0.00904, +0.02730] | +0.00668 [−0.01325, +0.02245] |
| UK statutory instruments | +0.00866 [−0.00591, +0.01992] | +0.00269 [−0.01512, +0.01668] |
| Encyclopedia | +0.04287 [+0.00656, +0.12556] | +0.02900 [−0.01656, +0.11424] |
| Books | +0.03615 [−0.00962, +0.11316] | +0.01882 [−0.00567, +0.04951] |

Positive values are improvements in bits per byte. The stronger output
credit in the frozen encyclopedia replay describes how the trained model
uses its correction. In the training factorial, choosing a useful input
basis at initialization produced the more consistent later gain. These are
separate effects on the same architecture and optimization budget.

![Input and output alignment effects at 256 and 2,048 updates](../demo/aligned-side-training.png)

Job array 55036514 completed all three paired seeds on the university-wide
RTX6000 partition. Exposure, example order and model size match the archived
corners. A separate arm-first calculation reproduced all 40 bootstrap
intervals. [Aggregate scores](aligned-side-training-aggregate.json)
