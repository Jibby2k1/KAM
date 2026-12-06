# Training for the full model's output distribution

Training the same state predictors against exact full-context output KL improves the time-ordered reader over squared state error on previously scored web and Federal Register. The effect is modest, and the token-identity reader improves much more. Adaptive token copying still leads every learned state arm. This rerun reuses the already-open domains and does not establish fresh transfer.

The paired initialization, host subsamples, training minibatches, width, basis, inputs and output cap are unchanged. The only training change is the objective. Complete-vocabulary teacher moments make the distillation loss exact for the frozen projected logit write. The fully normalized teacher retains 131,072 train and 49,152 validation targets. Its target log probabilities match the original capture exactly when using the same forward batching. The checkpoint and update scale are selected on original validation NLL. The comparison uses identical scored tokens in each row and keeps output projection fixed.

| Opened panel | Adaptive copy | Identity with state MSE | Identity with output KL | Ordered with state MSE | Ordered with output KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web, 512 hosts | 2.81592 | 2.83177 | 2.82483 | 2.83480 | 2.83441 |
| October–November Federal Register, 8 issues | 2.43023 | 2.51489 | 2.47503 | 2.53379 | 2.53194 |

The ordered output objective saves 0.000393 [0.000186, 0.000605] nats/token on web and 0.001855 [0.001508, 0.002258] on the regulatory panel versus squared state error. On copy misses the new ordered reader trails untouched cropped context by 0.000372 nats/token on web and has an unresolved +0.000134 gain on the regulatory panel. The earlier same-token donor substitution has an unresolved effect in both panels. Changing the training objective helps more when the head starts with explicit token-identity features. No result here isolates helpful contextual donor information.

The exact form of the training objective is the expected write score under the full teacher subtracted from the log normalizer under cropped context. The [Lean derivation](../predictive_geometry/LogitWriteGeometry.lean) checks its relationship to teacher-relative KL. The run used RTX PRO 6000 GPUs outside Bala. [Aggregate comparison](../receipts/output_objective/opened-result.json) · [Method](PROTOCOL.md) · [Job receipts](hpg-receipts.txt)

The opened comparison reproduced byte for byte in an isolated run.
