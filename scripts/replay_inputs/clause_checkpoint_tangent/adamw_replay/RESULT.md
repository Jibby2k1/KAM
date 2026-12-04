# What AdamW did at the clause-matcher checkpoints

We replayed the original generated training run in three arms and 12 fixed seeds. In the interval from 128 to 512 labels, the cosine between the realized effective-matrix update and its unpreconditioned Euclidean prediction was **0.734** for trained factors, **0.474** for frozen factors and **0.670** for a direct matrix. The full-minus-frozen difference was **+0.260**, positive in all 12 fits. The full-minus-direct difference was **+0.065**, positive in 11. Each arm contributes 144 original updates in this window. [Frozen replay](PROSPECT.md) · [Aggregate](adamw-trajectories.safe.json.gz)

| Training window | Trained factors | Frozen factors | Direct matrix |
| --- | ---: | ---: | ---: |
| 128 → 512 labels | 0.734 | 0.474 | 0.670 |
| 2,048 → 8,192 labels | 0.282 | 0.389 | 0.475 |

The differential evaluated on AdamW's **realized parameter displacement** predicts the full model's effective-matrix movement at **0.9998** cosine early and **0.99998** late. The two predictions answer different questions. The unpreconditioned prediction uses the current batch gradient as the parameter direction. The second prediction uses the displacement AdamW actually took. The near-alignment of the second shows that the local geometry describes the movement once its direction is supplied. Using the raw gradient alone gives much weaker agreement, particularly late.

At 128–512 labels, the full model's realized updates have mean cosine **0.934** with the known teacher. The same-model Euclidean prediction averages **0.657**. The exact product expansion assigns **0.620** of the realized **0.655** mean teacher projection to first-order terms and **0.035** to higher-order terms. Their sum agrees with the independently computed effective-matrix movement within \(2.03\times10^{-14}\). This observed trajectory includes AdamW's accumulated moments and weight decay together. Isolating either contribution requires separate accounting or intervention.

Both independent replays regenerate all 12 training panel digests, replay **9,216 optimizer steps** and reproduce **144 checkpoint files byte for byte**, with exact tensor shapes, strides and FP32 words. Only the original generated training role enters the replay. The estimates inform training geometry, while held prediction and natural-task transfer require their own comparisons. [Earlier checkpoint-only result](../RESULT.md)

A follow-up reconstructs the exact native parameter writes and separates their first-order contribution along the known teacher. In the full arm its observed diagonal acting on the current gradient accounts for **0.5090** of **0.6202**. First-moment substitution adds **0.1117**. These terms refer to the fixed optimizer state at each replayed step. [Optimizer step decomposition](step_decomposition/RESULT.md)

## Reproduce the replay

Validate the generated controls in fixture_replay_adamw.py. Run replay_adamw.py with the frozen prospect, original parameterization runner, original generator, selected-rates receipt and one retained main-fit archive. It reads the exact checkpoints and trains on CPU using the original deterministic batches. Run again against the second archive. The decoded safe aggregate has digest **ac04006e43ead4dd265e3b64604bf56d2afeb61813c5607745b69c4f421b1b72**. The replay runtime uses Torch 2.10.0 with one thread per process.
