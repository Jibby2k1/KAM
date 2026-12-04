# The last question token carries little of the evidence response at block 16

At the fixed SiLU checkpoint, removing the annotated witness lowers the teacher-forced score by **1.593 nats per answer token** relative to sham. Swapping the last question token's pre-add residual state accounts for **+0.00322** nats per token. Swapping the adapter write accounts for **−0.00030**. Both simultaneous intervals lie inside the predeclared **±0.05** equivalence range. This closes the tested earlier question-token pathway for a practically material effect on these development articles. [Registered experiment](PROTOCOL.md) · [Exact aggregate](cube-result.safe.json)

![The overall stock evidence response is about 1.59 nats per token, while changing either local component shifts the score by less than 0.007 nats per token at the simultaneous bounds](../../../docs/demo/media/nq-component-cube.png)

[Vector figure](../../../docs/demo/media/nq-component-cube.pdf) · [Plot reproduction](plot_nq_component_cube.py)

## What was crossed

In each of 52 articles, the model reads either the sham or witness-removed prompt. At the last question token after decoder block 16, the pre-add state and adapter write can each come from either version of that same article. The rest of the host computation remains in its native version. Evaluating the eight combinations gives the contribution of each factor averaged over all six orders of changing the inputs, including any interactions according to that fixed convention. Both original stock combinations replay exactly. All three fixed fits at SiLU update 256 use the same article and world labels. [Finite allocation proof](formal/ThreePathAllocation.lean)

| Teacher-forced score or allocation | Mean, nats per answer token | Paired 95% interval |
| --- | ---: | --- |
| Full sham minus removed, stock | +1.59260 | [1.26031, 1.95984] |
| Rest of the host computation | +1.58968 | [1.25780, 1.95676] |
| Pre-add residual at the target row | **+0.00322** | **[+0.00002, +0.00642]** |
| Adapter write at the target row | **−0.00030** | **[−0.00350, +0.00290]** |
| Pre-add minus adapter | +0.00352 | [+0.00032, +0.00672] |

The last three intervals are simultaneous over the registered family. Stock and remaining-host intervals are pointwise. The three fit-level pre-add effects are +0.00346, +0.00412 and +0.00209. For the adapter they are −0.00046, −0.00107 and +0.00064. The pre-add point estimate is larger, while the entire interval for their difference falls below the **+0.05** practical dominance margin. Neither branch meets the material-effect rule. [Paired whole-article bootstrap](grade/cube_statistics.py)

Even replacing the **whole** outgoing question row transports only **+0.00289 [−0.00023, +0.00631]** nats per token in the mean of the two opposing host transplants. The remaining host computation has almost all the stock contrast under the declared allocation. The result leaves open where in that computation the evidence travels. It motivates interventions on the source span itself and a cut where replacing both edited spans must exactly reproduce the other input. There is no registered independent confirmation of the closed question-row effects. Model architecture comparisons and generated answer accuracy are outside this development result.

## Execution

Owner preflight `54138157` verifies 624 archive states and seals the focal 156 article-by-fit pairs. The three HPG canaries `54138457_0`, `54138458_1` and `54138459_2` pass on both width extremes and both hosts. Full RTX Pro 6000 jobs `54138764_0`, `54138765_1` and `54138766_2` replay all eight combinations, using UF-DSI or Joel Harley. The owner-only grade `54139028` completes in 13 seconds and verifies every native stock replay plus all **1,248** score cells. The safe aggregate SHA-256 is `af81931913b9608933fcf6461198b04c756ada2fcb12485a631f742f0a25604b`. [Native batch](cube.sbatch) · [Owner scorer](grade/reduce_component_cube.py) · [Invented replay fixture](fixture_component_cube.py)
