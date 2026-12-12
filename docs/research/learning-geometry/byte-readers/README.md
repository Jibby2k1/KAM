# A radial advantage depends on token boundaries

A two-block decoder trained with radial scoring learned to depend on the size of its keys. On the original text encoding this helped slightly. The advantage failed to transfer reliably across encodings. A simple count reader beat every neural arm on repeated prefixes.

![Scores for three encodings and paired gains](../../../demo/byte-readers.png)

## One question shared by every encoding

Consider the prefix “the cat sat on the ”. The final four bytes, “the ”, appeared before. A local reader can vote for the next byte from earlier occurrences. Here it votes for “c”. To get the neural probability of “c”, sum the probabilities of every vocabulary item that begins with that byte, including items such as “cat”. This keeps exactly the same prefix and target across tokenizers.

Each of FineWeb-Edu, C4, arXiv and PubMed supplied 768 groups of four windows. Exactly 492, 476, 552 and 482 prefixes respectively ended in a repeated four-byte string. We froze one target per window, the first byte after the original 65-token prefix. Both segments were encoded separately. A boundary known to the evaluator need not be a natural generation boundary. The results describe these windows, which had already been used in other experiments.

## Prediction quality

| Encoding | Dot | Radial | SiLU query | Two-token counts | Radial savings vs dot |
|---|---:|---:|---:|---:|---:|
| Original | 3.6054 | 3.5883 | 3.6040 | 3.3524 | +0.0171 [0.0094, 0.0247] |
| Stream vocabulary with forced breaks | 3.7561 | 3.7475 | 3.7626 | 3.6365 | +0.0085 [0.0012, 0.0158] |
| Same vocabulary with free merges | 4.3305 | 4.3315 | 4.3329 | 4.1745 | −0.0010 [−0.0033, 0.0014] |

Bits per repeated next-byte decision, with collections weighted equally. Lower cost is better. With the original encoding radial also saved 0.0216 bits on nonrepeats. The evidence does not establish a special advantage for retrieval. Adding a fixed 30% vote from earlier matching continuations cut original dot cost to 3.0039 and count cost to 2.8941. Those mixtures operate only on this byte decision.

| Encoding | Dot | Radial | SiLU query | Radial savings vs dot |
|---|---:|---:|---:|---:|
| Original | 2.7481 | 2.7316 | 2.7478 | +0.01656 [0.01620, 0.01694] |
| Forced breaks | 2.7723 | 2.7657 | 2.7742 | +0.00658 [0.00628, 0.00687] |
| Free merges | 2.7115 | 2.7113 | 2.7112 | +0.00016 [0.00008, 0.00025] |

Bits per byte over all 1,637,450 target bytes, using token sequence cost divided by byte length within each collection and then averaging collections. Free merges led on this neural metric even as the first-byte probe deteriorated. The [count-based segmentation comparison](segmentation.json) went the other way. It compares a count law mixed with suffix votes under three fitted policies. The results depend on the reader and scoring unit.

**The registered joint test failed.** Both savings had to clear 0.001 bit at the adjusted lower bound in all encodings and improve in all three seeds. One forced-break seed lost on repeats. Free merges missed both thresholds. Intervals use 12,000 paired whole-host or paper draws with .025/6 tails, conditional on three fits. Seeds 8711–8713 used the same starting weights and row order within seed. Each 635,742-parameter model saw 16,384 training windows in 512 AdamW updates. The byte exposures were matched. Token counts and computational work differ. These are small-scale score ablations, with no evidence of a general KAM advantage.

## What changed inside the model?

Before common scaling, the difference in radial scores between keys k and l equals

    q·k − q·l − (‖k‖² − ‖l‖²)/2.

For q = 1 and keys 3 and 1, dot scores are 3 and 1. Subtracting half the squared key lengths gives −1.5 and 0.5, reversing the ranking. Equal-length keys preserve the dot score difference. [Three Lean theorems](KeyPenalty.lean) verify the difference, equal-length identity and exact ranking condition for real vectors in finite dimension. The [axiom audit](KeyPenalty.audit) covers the algebra only.

The post hoc intervention replayed each trained model at the original and free-merge settings. We verified identical parameter hashes and predictions before changing either layer. Removing the key penalty from the original radial model increased cost by 0.12957 bits per byte. Reassigning the same penalties by a half-turn within every visible prefix increased it by 0.13174. Adding the correct penalty to trained dot attention also increased cost, by 0.07594. Under free merges the removal cost was only 0.00201.

The original radial model with its penalty removed cost 0.11301 more than ordinary dot. Restoring the penalty saved 0.12957. Their difference gives the much smaller 0.01656 advantage after training. Dependence on a component can be much larger than its net advantage over another trained model.

## Evidence and scope

[Protocol](PLAN.md) · [Intervention](PATCH.md) · [Scores](summary.json) · [Paired comparisons](paired.json) · [Intervention estimates](effects.json) · [Aggregate checks](check.py)

W, S and F denote original, forced and free. In effects.json each row gives the trained advantage, removal cost, remaining advantage with the penalty off, shuffled penalty cost, gain from adding the penalty to dot, and shuffled minus aligned cost on dot. The accompanying Python files document training and analysis. Private token tapes, individual forecasts and cluster receipts are excluded. Run python3 check.py to verify the published score identities without those inputs.
