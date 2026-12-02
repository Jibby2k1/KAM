# DREAM dialogue comprehension

All 2,040 questions in the pinned author's development release are scored in their original three-choice order. The same untouched Llama 3 8B Instruct and three matched KAM and dot-adapter checkpoint pairs see either the full dialogue or the question and choices alone. No fitting or tuning uses DREAM. [Author release](https://github.com/nlpdata/dream/tree/bb64644c209cb6497bb9e13244fbf220c900a740)

| Reader | Full accuracy | Without dialogue | Full token-normalized accuracy | Full character-normalized accuracy | Full option NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 75.39% | 35.49% | 74.80% | 73.92% | 1.3815 |
| KAM, three-seed mean | 76.55% | 35.33% | 76.08% | 75.98% | 1.1761 |
| Dot, three-seed mean | 75.65% | 35.36% | 75.77% | 75.59% | 1.1715 |

The paired accuracy gain is **+0.90 points** with a 95% interval **[+0.24, +1.57]** over 1,277 dialogue and repeated-item components, conditional on the three frozen seed pairs. All three points are positive. The upper bound excludes the registered **+2-point** useful gain. Option NLL changes by +0.0046 [−0.0152, +0.0246]. Token- and character-normalized accuracy have paired intervals that include zero. Giving the dialogue improves every reader by 39.90–41.57 points in these matched prompts. [Ordinary aggregate](ordinary-v1.safe.json) · [Frozen decisions and grouping](source-stage/PROSPECTIVE_E361.md)

![DREAM dialogue context changes accuracy by roughly 40 points. KAM minus dot changes it by 0.90 points, with the paired interval below the 2-point target.](dream-accuracy.png)

The seven frozen readers ran on HPG RTX PRO 6000. Array 53818902 and the CPU seal 53818904 completed. Every reader scores all 12,240 question × visibility × choice rows with exact generated reference parity. An independent owner replay reproduces the aggregate byte for byte after authenticating the numeric seal. Author choices stay with the owner and the package contains source code, receipts and aggregate metrics. [Source receipt](source.safe.json) · [Reader seal](qualification-ordinary-v1.safe.json) · [Compute contract](compute-stage/COMPUTATIONAL_E361.md) · [Separate six-order assessment](../dream_parity_stopping_replay/README.md)
