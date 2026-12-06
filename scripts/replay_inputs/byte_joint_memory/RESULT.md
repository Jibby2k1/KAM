# Joint byte pretraining with a causal successor read

Four small language models start from identical widened dot-attention weights. The baseline predicts the next byte directly. The fixed lexical variant can also copy continuations of earlier matching contexts. Two variants learn six weights in that cache, either by scoring records individually or by grouping the records that predict the same next byte. The decoder updates jointly with each read. Memory sees only the same 128-byte input window as attention. Each seed presents the exact same 2,097,152 training targets to every neural variant and to a dev-selected byte count model.

The pretraining corpus and test are from the previously used WikiText-103 publisher split. This is a matched ordinary-LM pilot on historical test text. It is separate from the [fresh two-backbone frozen study](../token_fiber_read/RESULT.md). [Training protocol](TRAIN_PROTOCOL.md)

## Historical held likelihood

The test includes **1,272,448 next-byte targets across 61 articles**. The table averages three paired seeds. The learned cache reduces the local Transformer's loss, and learning the six score weights gives a further gain over the fixed cache. A five-byte context count model trained on the same windows has much lower absolute loss. The count model matches data exposure and uses a different parameterization, storage budget and computation.

| Arm | Nats/byte | Bits/byte |
| --- | ---: | ---: |
| Local dot Transformer | 2.472178 | 3.566599 |
| Fixed lexical read | 2.457398 | 3.545275 |
| Learned record read | 2.455924 | 3.543149 |
| Learned grouped read | 2.455904 | 3.543121 |
| Five-byte context count | 1.480840 | 2.136400 |

The grouped read improves over local by **0.016274 [0.014324, 0.018400]** nats/byte, and over the fixed read by **0.001493 [0.001369, 0.001615]**. Against learned record scoring the gain is **0.000019 [0.000004, 0.000034]**, far below the registered 0.001 threshold. That practical comparison fails even though the document-paired interval is positive. The count model beats the grouped read by **0.975065 [0.942107, 1.005263]**. These intervals resample articles and average the paired seeds. The fixed mixture weight and the absence of context outside the input window limit the read's possible benefit.

Removing the cache at inference raises the grouped model's loss by **0.015349 [0.013295, 0.017568]** while keeping its trained Transformer logits fixed. The fixed lexical variant rises by **0.013915 [0.011990, 0.016022]**. This ties most of the grouped model's observed gain to its active cache under this intervention. The same-exposure grouped optimizer loop runs in **3.75–3.82 seconds** on these Turin L4 fits, versus **2.98–3.02 seconds** for local. The timers cover training updates and omit evaluation, data staging and scheduler time. [Article-level contrasts](result.json) · [Timing and learning curves](../../../docs/demo/media/byte-joint.png)

## Validity checks

The four arms share a 39,756-weight initialized body. The learned heads add six weights each. Both learned variants reproduce the fixed lexical prediction exactly at initialization. Their first score gradients agree in the fixture. The causal inventory matches independent brute prefix enumeration and its candidate outputs remain unchanged after edits to unobserved future bytes. Each final checkpoint trained on the locked window order. The count control independently reproduces that ordering and selects five previous bytes on development. [Fit seal](JOINT_FIT_SEAL.json) · [Head fixture](head-fixture.txt) · [Equal-data count settings](count-fit.json)


## Replay

Use the exact private article-bounded tape and pinned source implementation from the [WikiText recurrence study](../wiki_recurrent_byte_pretraining/RESULT.md). Inherit its byte-model and tape loader modules. Run the sealed train, test and aggregate jobs in that order, checking the count-model training order against each neural seed. The checked-in fit and test receipts carry aggregate values and anonymized article rows. No source text, model weights or article names are included. All six model fit and test tasks ran on non-Bala Turin L4s, and the CPU aggregate was reproduced byte for byte. [Training receipts](bridge-fit-receipt.txt) · [Evaluation receipts](joint-test-receipt.txt) · [Replay checksum](test-replay.txt)
