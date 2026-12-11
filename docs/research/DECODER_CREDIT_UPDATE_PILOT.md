# Can a prediction check choose a better AdamW update?

A two-host check can limit the harm of some full decoder-credit updates. In this pilot it does not consistently choose better updates than applying the same average correction everywhere. A cap on how far the predictions move does about as well as a constant reduction.

![Active loss changes for one-step candidates, with separate starts, matches in correction size, and a held test oracle.](../demo/decoder-credit-update-pilot.png)

## Same start, separate check and test hosts

From the two saved 8,192-update histories, we restore the same AdamW moments for the ordinary and floor proposals. Each of 24 trial families uses a new fit batch and separate two-host calibration and test panels. The three seeds are paired. Interpolation between the two parameter endpoints gives correction scales of 0, 0.25, 0.5, and 1. The active check takes the largest scale that does at least as well as the ordinary step on the calibration tokens. The KL cap uses the median full-correction KL on calibration. Both methods get a matched constant-scale control and another control that rotates the calibration choices across trials.

Here are gains in micro-nats per target on **5,562 next-token targets**. Intervals resample trial families and hold the seeds fixed. The test oracle selects the best candidate on the test itself and measures available headroom.

| Candidate | Ordinary starting history | Floor starting history |
|---|---:|---:|
| Full floor correction | −26.71 [−87.91, 32.87] | −83.88 [−130.38, −37.10] |
| Active check | +4.28 [−44.23, 56.43] | −20.13 [−46.71, 3.59] |
| Active check's mean scale | −6.28 [−32.89, 20.15] | −23.54 [−38.81, −8.30] |
| Rotated active checks | −25.19 [−61.33, 6.28] | −31.15 [−64.63, −0.31] |
| KL cap | −14.99 [−52.80, 22.90] | −63.19 [−100.82, −29.24] |
| KL cap's mean scale | −18.82 [−64.39, 25.62] | −62.26 [−97.23, −27.07] |
| Test oracle | +69.65 [35.05, 111.92] | +31.36 [14.26, 53.21] |

Against taking the full correction every time, the active check gains **+63.75 [26.23, 98.78]** from the floor start. Its direct gain over the matched mean scale is **+3.41 [−17.81, 22.68]**. From the ordinary start the direct gain over the mean scale is **+10.56 [−20.59, 44.48]**. The active check fails the registered criterion in both histories. Calibration and held active gains of the full correction correlate only **0.055–0.321** across the six seed-by-history comparisons. [Aggregate effects, including decoder-only loss and KL](DECODER_CREDIT_UPDATE_RESULTS.json)

## Does an exact derivative help?

The active model's memory scores depend in part on the decoder, although training detaches that cue. In an additional eight-panel numerical audit, differentiating through the cue matches **48/48** observed finite-difference signs. The detached derivative already matches **47/48**. The median cosine between the two gradients exceeds **0.99998** in both histories.

We then adjusted the floor proposal so its linearized active effect could do no worse than the ordinary proposal on the calibration panel. Lean verifies the local bound and shows that the adjustment is the smallest along the chosen direction. The measured calibration loss improves, while the held comparison against the full correction gives **−11.38 [−31.33, 7.00]** and **+3.95 [−26.37, 26.49]** micro-nats per target, respectively. The numerical audit finds little evidence that the detached cue is the main cause of the weak probe transfer. [Exact directional audit](DECODER_CREDIT_DERIVATIVE_RESULTS.json) · [Lean derivation](ActiveCorrection.lean) · [Axiom audit](active-correction-axioms.txt)

The one-step gate and the three seeded tasks finished in HPG arrays 55235845 and 55235846. The derivative audit finished in 55235979. All used the RTX partition with zero Bala reservations. These are single-step replays on host-disjoint web panels. A full training trajectory or independent publisher could behave differently.
