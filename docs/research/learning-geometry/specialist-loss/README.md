# Matching the training loss to the deployed predictor made little difference

In the [specialist model](../space-specialist/), a count rule decides whether a space is followed by another space. On exits, the neural decoder distributes the remaining probability among all other tokens. The earlier training recipe skipped repeat losses but still penalized the decoder for predicting another space when a run ended. Could that wasted penalty explain its limitations?

## Three ways to train

* T skips repeat targets and divides the loss by the remaining number of targets in each batch.
* B keeps exactly those loss terms and divides by the original number of targets.
* C uses the B denominator. After a space, it also excludes the space score from the neural normalization on exits.

For a target y ending the run, the deployed negative log likelihood is

    −log(1 − r) − z[y] + log Σ_{j ≠ space} exp(z[j]).

The fixed probability r has no neural gradient. At repeats, the entire cost is −log r. Thus C trains exactly the parameter-dependent portion of the deployed loss. Shared parameters still learn from other positions.

## Results

Savings in millinats per token with identical fixed counts at evaluation. Positive favors C.

| Panel | Dot C vs B | Paired C vs B | Dot C vs T | Paired C vs T |
|---|---:|---:|---:|---:|
| Europe PMC | +0.043 | +0.048 | +0.396 | +0.385 |
| Kubernetes | −0.112 | −0.132 | −0.017 | −0.104 |
| Reuters | −0.071 | −0.047 | +0.600 | +0.634 |
| BillSum | +0.105 | +0.111 | −0.796 | −0.788 |

All eight C versus B intervals crossed zero. Combining the two changes still moved mean loss by less than one millinat in every cell. The original advantages over ordinary training on Reuters and BillSum survived, but the correction itself fell short of the five-millinat target. Neither architecture cleared the broad test against ordinary training. No claim about equivalence or fresh code performance follows.

[All 48 tests](gates.csv) · [Loss, perplexity and accuracy](metrics.csv). CSV losses use nats. D denotes dot, O paired and A ordinary training. Edit 1 uses fixed counts. Raw scores are diagnostic. These are the same four previously examined panels, 16 paired starts with 512 updates each. We resampled starts and windows on Reuters and BillSum, starts and journals on Europe PMC, and starts and author or text groups on Kubernetes. Tests required 13 positive starts, a positive lower bound from 50,000 paired draws with 95% Bonferroni adjustment over 48 comparisons and at least five millinats saved. All parent T models and prior scores matched. 25 HPG L4 jobs used 751 GPU-seconds across Joel Harley (15) and SPS (10).
