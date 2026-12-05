# The first table row weakens Llama’s evidence interaction

Moving the same county evidence into the first printed row makes the adjusted interaction **4.789 logits less negative [4.262, 5.312]** than at the later three rows. All **3,456** stock views are correct. The interval resamples the 24 counties with every rotation and paired intervention intact. The result passes the registered first-row attenuation criterion. [Frozen protocol](PROSPECT.md) · [Checked score receipt](position-grade-54297574.safe.json)

![The within-county crossover gives a near-zero interaction at row one and a negative interaction in the later rows.](../../../../docs/demo/media/georgia-position-crossover.png)

## What moves in the crossover

The three-region experiment transplants states at the evidence row, the six bridge tokens before the answer, and the answer-prefix colon. For each table order, the third-order interaction is the change in how the evidence and bridge edits work together when the colon is also edited. The adjustment subtracts that interaction measured after editing a same-width row unrelated to the question. [Original Georgia effects and controls](../georgia_cube_replication/RESULT.md)

| Printed target row | Adjusted interaction (logits) | Unadjusted interaction (logits) | Correct stock views |
| --- | ---: | ---: | ---: |
| 1 | −0.093 | −0.265 | 864 / 864 |
| 2 | −7.392 | −7.468 | 864 / 864 |
| 3 | −4.203 | −4.281 | 864 / 864 |
| 4 | −3.050 | −3.044 | 864 / 864 |

The unadjusted first-minus-later contrast is **+4.666 [4.100, 5.227]**. The unedited reader gives the same correct answer under each rotation, even as the intervention changes how its internal states combine. The crossover holds each county, its numbers, the query, and the answer choices fixed. Moving the target changes both its token position and the sequence of surrounding rows. The effect identifies these balanced reorderings in one frozen Llama reader. Separating position from neighbor order would require a different intervention. [Exact source replay and Lean checks](SOURCE_RESULT.md)

The twelve registered GPU workers completed under UF DSI and Joel Harley accounts. Independent CPU grade **54297574** verified every tape before opening answer orientation. Only the aggregate was released, with SHA-256 `4e0548b5c0a93f46655f9fdca8790e762a361ac4c2ced107283504163c5a4c0b`. [Vector figure](../../../../docs/demo/media/georgia-position-crossover.pdf)
