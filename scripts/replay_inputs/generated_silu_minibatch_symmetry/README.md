# Exact-zero SiLU learning under different minibatches

All schedules used the same 192 generated training views once per epoch, four 48-view updates per epoch, 96 total updates and 104 trainable scalars. The computations reused the prior grouped FP64 gradient routine, with consecutive groups of four in each scheduler. Within each optimizer, only the order and composition of the minibatches changed.

At zero input weights, let $S=\sum_i y_i x_i$, let $v$ be the nonzero readout, and let $B$ be the minibatch width. The input gradient is $-vS^T/(4B)$. The readout gradient is zero. Complete quartets canceled exactly for all six seeds. Individually shuffled, class-balanced batches generated input-gradient norms of 0.0690–0.0887. Unrestricted shuffling produced norms of 0.0662–0.0940. Summing each supplied binary64 input as an exact rational reproduced the grouped gradient to within $3.5\times10^{-18}$ maximum coordinate error. Reversing the order of the same examples also preserved the signal.

| Exact-zero minibatches | AdamW ordinary | AdamW shifted | SGD ordinary | SGD shifted |
| --- | ---: | ---: | ---: | ---: |
| Whole quartets | 0/384 | 0/384 | 0/384 | 0/384 |
| Individually shuffled, per-step class balance | 384/384 | 360/384 | 0/384 | 0/384 |
| Unrestricted shuffle | 383/384 | 349/384 | 0/384 | 0/384 |

All table entries require the model's own margins to classify all four observations correctly. The known four-view parity projection separates interaction coefficients from constant and main effects. The two shuffled SGD schedules gave positive, roundoff-separated projected signs on 128 and 192 shifted quartets. Every one of their unprojected strict SGD scores still failed. The projection uses all four outputs and the known factor layout. The tiny-perturbation control further distinguishes sign fluctuations of the projection from margin learning.

```sh
python3.11 -B scripts/replay_inputs/generated_silu_minibatch_symmetry/verify_public.py
```

The generated experiment reproduced byte for byte. To regenerate it under the locked runtime from the repository root, run

```sh
python3.11 -B scripts/replay_inputs/generated_silu_minibatch_symmetry/run.py run \
  --binding scripts/replay_inputs/generated_silu_binding_signal/gradient_scale/run.py \
  --zero scripts/replay_inputs/generated_silu_binding_signal/zero_symmetry/run.py \
  --output /tmp/minibatch-replayed.json
```

[Complete generated results](../../../results/general_benchmarks_evidence_loss/ld-generated-silu-minibatch-symmetry.json.gz) · [Frozen protocol](protocol.json) · [Prior floating-point symmetry check](../generated_silu_binding_signal/README.md)
