# E402 · TimeDial with four balanced answer orders

Score the same 1,104 challenge questions and seven frozen Llama 3 8B Instruct checkpoints used in E389. In the four cyclic orders each choice occupies each letter once. Both original full-dialogue layouts reproduce all 2,208 original score rows bitwise in every reader. The two additional full layouts and the four options-only layouts preserve answer identities. The options-only prompt contains neither the question nor the dialogue.

| Exact top-two accuracy | Untouched | KAM | Dot | KAM − dot [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Full dialogue, original order | 69.66% | 69.44% | 65.01% | +4.44 [2.96, 5.95] points |
| Full dialogue, four-order pooled | 77.99% | 79.35% | 78.59% | +0.75 [−0.06, +1.59] |
| Options only, four-order pooled | 66.21% | 66.58% | 65.91% | +0.66 [−0.53, +1.86] |
| Full dialogue, correct in every order | 50.91% | 49.25% | 37.26% | +11.99 [10.17, 13.84] |
| Options only, correct in every order | 2.72% | 3.23% | 0.42% | +2.81 [1.94, 3.75] |

The four-order primary misses its +2-point practical and positive-interval gates. The paired full-minus-options interaction is **+0.09 [−1.35, +1.56] points** and also misses. The strict four-order secondary favors KAM over adapted dot, and untouched Llama leads KAM by 1.66 points. In the four-order pooled secondary comparison, KAM leads untouched by 1.36 [0.46, 2.31] points. The follow-up shares the original 936 source proxy components and checkpoint pairs. It evaluates answer-order and visibility sensitivity on that panel.

All seven Joel RTX jobs in 53835228 and the CPU bridge 53835229 completed. The owner repeated the sealed aggregate byte for byte. [Frozen protocol](owner-stage-v1/PROSPECTIVE_E402.md) · [Exact bridge](qualification-v1.safe.json) · [Full aggregate](grade-v1.safe.json) · [Original author metric](../timedial_matched/README.md)
