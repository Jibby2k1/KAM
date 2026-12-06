# A reliability gate partly recovers shift loss and fails the native retention rule

A learned gate interpolates between two frozen reads, with unchanged records, base probabilities, membership and total distant vote. Both endpoints use the same 0.15-nat probability floor. The static blend chosen on the mixed development split always uses the unverified read. The learned source-aware gate reduces its average weight on the utility read from 0.57–0.64 on native panels to 0.29–0.31 on paired +3 stress panels. Despite this separation, it does not preserve the native gains well enough to qualify on new sources.

| Opened cohort | Unique target bytes | Mixed gain over fixed blend | Native gain vs always-utility | Mixed source gate vs query gate | Mixed endpoint oracle gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText | 57,344 | +0.00011 [0.00005, 0.00019] | −0.00065 | +0.00021 | +0.00275 |
| Senate | 32,768 | +0.00173 [0.00144, 0.00204] | −0.00311 | +0.00001 | +0.00755 |
| Gutenberg | 32,768 | +0.00490 [0.00437, 0.00547] | −0.00698 | −0.00042 | +0.01514 |
| Federal Register | 32,768 | +0.00179 [0.00135, 0.00219] | −0.00349 | −0.00009 | +0.00918 |

Positive gain means a reduction in protected NLL, in nats per byte. The mix is an equal average of the native and edited banks for each target and is specific to the study's artificial corruption treatment. It gives no estimate of the prevalence of corrupted values. Intervals resample entire documents and pair models and seeds. The same three 32-article fit roles and separate 20 calibration articles were reused. Only +1 substitutions appear in fit and calibration. The +3 substitutions are unseen by the coefficients, and all four scored corpora are previously opened.

The registered rule requires a mixed gain of at least 0.001 with a positive interval on three of four cohorts and no clean loss above 0.002 on any cohort. The gate clears the first condition and fails the second on three cohorts. It never changes the retrieved inventory or sees the treatment label. The query-only control has the same parameter count and inference-visible predictors, apart from a matched set of nonlinear query covariates in place of historical plausibility covariates. The endpoint oracle knows which endpoint assigns more probability to the target. It measures the headroom of endpoint choice, not a trainable classifier's expected gain.

![The learned gates miss much of the endpoint oracle headroom, and the source-aware gate breaches the native loss limit on three text cohorts](../../../../docs/demo/media/reliability-router.png)

## Binary report of the headroom mechanism

For two outcomes with fixed total probability, normalized predicted share uniquely minimizes expected log loss when it equals the conditional target frequency. If the two positive-probability regimes have different target frequencies, any one shared predicted share has strictly larger loss than using the two calibrated shares. Lean verifies these statements for interior probabilities. The numerical fixture also checks the closest attainable share when the two outcomes are constrained by a common base and fixed dose. The theorem pertains to the stated two-outcome model, not whether the observed text features identify the regime. [Proof](BinaryReliability.lean) · [Axiom audit](binary-lean-verification.txt)

## Reproduction

The pipeline uses the inputs from the parent [authenticity comparison](../REPRODUCTION.md), [utility fit](../utility/RESULT.md) and [independent utility transfer](../utility/transfer/RESULT.md). Put the parent probability-floor scripts on PYTHONPATH and pass the exact HPG roots or local reconstructions to the fit, opened +3 builder, sealing and scoring entry points. The held seal binds all controller receipts, source manifests and fit hashes. The six initial HPG tasks completed on CPU. [Protocol](PROTOCOL.md) · [Results](run/result.json) · [Slurm receipts](hpg-receipts.txt)

The independent HPG replay reproduced the aggregate byte for byte. [Replay digest](HPG-REPLAY.txt)
