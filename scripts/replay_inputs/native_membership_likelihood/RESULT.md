# What changes when persistent memory keeps its stock support set?

The frozen nonlinear and affine score edits change the first contextual head's write. In three T-KAM-F decoders they can also change the top four supports in later persistent memory reads. For each edit, compare the ordinary live model with an otherwise matched replay that retains the stock set at the terminal query. Recompute weights from the current scores and original temperature. When membership already agrees, retain live order and arithmetic exactly.

## Held cohort effects

| Corpus, T-KAM-F only | Edit or contrast | Live minus locked NLL | Adjusted interval |
| --- | --- | ---: | ---: |
| WikiText | Residual | +0.002814 | [+0.000423, +0.005613] |
| WikiText | Affine | +0.002506 | Descriptive |
| WikiText | Residual minus affine effect | +0.000308 | [−0.004027, +0.004782] |
| TinyStories | Residual | +0.000215 | [−0.000542, +0.001048] |
| TinyStories | Affine | −0.000669 | Descriptive |
| TinyStories | Residual minus affine effect | +0.000883 | [−0.000231, +0.002101] |

Positive live-minus-locked NLL favors the stock-membership replay. Each corpus has 128 original held groups and three equally weighted routed checkpoints. The TinyStories effects are descriptive. On WikiText the residual effect interval excludes zero, while its lower bound misses the +0.001 practical threshold and the residual-minus-affine interval includes zero. The registered joint mechanism gate is therefore unmet. The practical control comparison needs both the isolated residual effect and evidence that its response differs from affine.

In WikiText, affine changes membership on 193/384 checkpoint–article views and the residual on 52/384. In TinyStories these numbers are 202/384 and 50/384. Within either corpus, every view with unchanged live membership reproduces logits bitwise under the locking rule. Every T-WIDE view is exact across live and locked because these models lack the persistent read. The altered first-head writes and other suffix operations remain unchanged. This attributes a controlled effect to allowing memory membership to change on these cohorts. A claim about a new independent population needs fresh held inputs.

## Fidelity and scope

The two ordinary live endpoints reproduce all original E716/E720 terminal logit words. Each GPU ran without labels. CPU grading authenticates the original and intervened envelopes before opening the existing held label key. The first CPU launch rejected read-only NumPy memmap objects at an exact ndarray boundary. The reviewed adapter accepted the same hash-checked bytes through a read-only ndarray view and kept the original grade inputs and statistic unchanged.

| Role | Native Joel GPU | Owner CPU grade |
| --- | ---: | ---: |
| WikiText | 53988268 | 53988970 |
| TinyStories | 53988270 | 53988971 |

This secondary design was specified after the earlier WikiText transfer result. Its scope is the same six checkpoints and original source groups. [Prospective membership intervention](PROSPECTIVE_E735.md) · [WikiText aggregate](wikitext.safe.json) · [TinyStories aggregate](tinystories.safe.json) · [Hard-route jump theorem](../native_route_rounding/formal/README.md)
