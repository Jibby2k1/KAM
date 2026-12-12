# The first block learns to depend on how text is split

A radial attention head subtracts a penalty for large keys. What happens if we remove that penalty from a trained model, or add it to a model trained without it? We switched the rule in each of two blocks while leaving the weights fixed. The answer changed sharply with the way we split text into tokens.

![Block effects over training and predictions by seed](../../../demo/blocks.png)

## Two separate questions

**Reliance.** Switching both blocks from dot to radial changed predictions differently depending on the rule used during training. Holding vocabulary fixed, restricting merges at whitespace increased this interaction by 163.36 millibits per target byte at update 512. The first block contributed 154.25, or 94.4% of that difference. The interaction increase was positive for all 12 source and seed comparisons. It was already prominent at update 128. Three checkpoints cannot tell us the exact onset.

**Prediction.** Comparing each model under its own rule, the same restriction increased radial's average advantage by just 6.42 millibits per byte. That difference was positive on 10 of 12 comparisons. Seed 8713 reversed on arXiv and PubMed. The consistent performance criterion failed. The 94.4% figure refers only to the interaction, never to an improvement in prediction.

| Encoding | Training targets | Native radial savings | Interaction | First block | Second block |
|---|---:|---:|---:|---:|---:|
| Original W | 2,097,152 | 16.56 | 205.51 | 206.51 | −1.00 |
| Restricted S | 2,462,995 | 6.58 | 167.40 | 155.74 | 11.66 |
| Free F | 1,443,989 | 0.16 | 4.04 | 1.48 | 2.55 |

Scores are means over four sources with three paired seeds, in millibits per target byte at update 512. Contributions may have opposite signs. W uses a separate vocabulary. S and F share the same byte-stream vocabulary. S applies it separately to runs of ASCII whitespace and non-whitespace. F permits merges across these boundaries. All three decode to identical prefixes and suffixes. S requires about 71% more training targets than F, changing context length, token frequency and compute. The comparison isolates the effect of the segmentation policy as implemented. It cannot identify which consequence of that policy explains the result.

### Matched segmentation differences

Positive values favor S over F for the specified contrast. Brackets are nominal paired 95% intervals resampling 768 groups per source, conditional on three fits. These intervals do not estimate variation over training seeds.

| Scored source | Native advantage difference | Interaction difference |
|---|---:|---:|
| FineWeb-Edu | 7.87 [7.42, 8.33] | 179.52 [177.46, 181.61] |
| C4 | 7.40 [6.96, 7.84] | 177.23 [174.93, 179.54] |
| arXiv | 7.08 [6.59, 7.56] | 140.73 [137.96, 143.50] |
| PubMed | 3.32 [2.85, 3.81] | 155.95 [153.45, 158.41] |

## A worked intervention

![Frozen swaps on the two web sources](../../../demo/attention-crossover.png)

On original FineWeb-Edu, turning on radial scoring cost the dot-trained model 76.91 millibits per byte. It saved the radial-trained model 138.40. Subtracting the two effects gives a 215.31 interaction. Comparing the models in their native modes gave a much smaller 17.12 advantage. Reassigning each key's penalty to the next visible key, cyclically within each causal prefix, also hurt the radial-trained model. A swap can disrupt a trained computation even if that computation offers little advantage over a separately trained alternative.

## Derivation

For one query the radial score before scaling is

    −‖q − k‖²/2 = q·k − ‖k‖²/2 − ‖q‖²/2.

The last term shifts every visible score by the same amount. Its exponential cancels between numerator and denominator. Thus switching from dot to radial attention consists of subtracting half the squared key norm before scaling. This is a parameter-free ablation of KAM. Adding the query term back is a negative control.

Let G(i,j) be the score of radial-trained weights minus the score of dot-trained weights when block one uses rule i and block two uses rule j. Use 0 for dot, 1 for radial, and higher scores for shorter code lengths. The interaction G(1,1) − G(0,0) asks how much the effect of switching attention rules depends on training. The ordinary model comparison instead compares each set of weights in its native mode.

For the first block, average its effect when it switches before and after the second block. Do likewise for the second.

    A = [G(1,0) − G(0,0) + G(1,1) − G(0,1)] / 2
    B = [G(0,1) − G(0,0) + G(1,1) − G(1,0)] / 2

The sum A + B is the interaction and A − B is G(1,0) − G(0,1). This symmetric allocation does not assume independent blocks. The [Lean proof](RowShift.lean) verifies the softmax identity and both algebraic identities. The [axiom audit](RowShift.audit) concerns the mathematics, while the numerical results come from interventions.

## Controls and limits

We replayed the [earlier two-block decoders](../byte-readers/README.md) on previously examined data. Each decoder has 635,742 parameters and three heads per block. Each saw 16,384 training windows once in 512 AdamW updates. We used 12,000 paired group resamples with PCG64 seed 87113 and measured suffix code length for the specified segmentation, not marginal likelihood over possible tokenizations. The first block's contribution exceeded the second's in W and S for all seeds and panels. F had a small second-block lead whose FineWeb-Edu interval included zero. Reversing one head at a time in radial S hurt most in block one. Head numbers cannot be assumed to align across independent seeds.

The first replay attempt stopped at the update-128 hash check because of a one-step learning-rate offset. Correcting the schedule reproduced all 54 archived parameter hashes and the final native loss arrays exactly. The row-constant control moved any window by at most 0.000027 nats. An independent calculation checked all 432 single-head changes. Neither the intervention nor the formal proof establishes broader transfer or a full KAM pretraining advantage.

[Aggregate effects including head reversals](effects.json) · [Byte and token counts](bytes.json) · [Web swaps](cross.json) · [Checks](check.py) · [Plot source](plot.py)
