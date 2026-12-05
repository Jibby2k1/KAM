# The colon changes the interaction on independent Georgia counties

The frozen Llama reader replicated both prespecified interaction decisions on **24 Georgia counties** and **864 mirrored target-changing pairs**. With the answer-prefix colon at stock, the prompt and six assistant bridge tokens together gained **+2.619 [1.739, 3.500] logits** beyond their individual contributions. With the colon edited, their interaction was **−1.136 [−2.016, −0.255] logits**. Intervals are simultaneous across eight planned contrasts. [Source registration](PROSPECT.md) · [Texas comparison](../texas_prefill/causal/propagation_cube/RESULT.md)

| Difference in native logits | Georgia mean | Simultaneous 95% interval |
| --- | ---: | ---: |
| Prompt × bridge, colon stock | +2.619 | [1.739, 3.500] |
| Prompt × bridge, colon edited | −1.136 | [−2.016, −0.255] |
| Change across colon states | −3.755 | [−4.636, −2.874] |
| Change after subtracting the other changed-row control | −3.658 | [−4.539, −2.777] |

The other changed-row control shows that the interaction depends on transferring the target evidence in the early residual. Across both recipient directions, copying all three edited regions switches **444 of 864** exact answer pairs. Editing the other changed row switches **0 of 864**. All 864 stock views are correct and every county passes the stock gate. The adjusted third-order point estimate is close to zero when the target row is first and negative in the other three printed positions. Each stratum contains different counties. This is a mechanistic replication in the same frozen standard Llama reader using structured census prompts and the exact supplied answer format.

## Verification

HiPerGator array **54287174** completed under UF DSI on three non-Bala GPUs with raw job IDs **54287358**, **54287359** and **54287174**. The earlier array **54286802** stopped before scoring because the archive added extra metadata to the blind directory. The retry used the original verified source and scoring code. It completed **29,376** main forwards, **48** support forwards and **12** head reprojections. Independent CPU grade **54289769** verified the three tapes before opening the orientation. The [aggregate and receipts](georgia-cube-grade-54289769.safe.json) have SHA-256 `d90a44d7ce0965571216adc4a10d67c87a792890093d8cf058355416be46de90`. [Independent grading procedure](owner_grade/EXECUTION.md) · [Figure replay](plot_replication.py)
